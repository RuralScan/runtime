"""Load one catalog variable on the grid, from wherever it lives, and say where it came from.

There is no silent fallback to made-up data: if a variable cannot be loaded, the reason is returned so it can be
read. Made-up arrays exist only for offline tests and are labelled as synthetic everywhere.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import per_pixel
from ..grid import Grid
from ..rasters import TOPSOIL_LAYERS, WORLDCOVER_CODES, thickness_weighted
from ..variables import FILE, GEE, VarSpec
from . import gee, hf, zarr_store
from .cache import LayerCache
from .synthetic import synthetic_variable


@dataclass
class LoadContext:
    grid: Grid
    order: Sequence[str] = ("local", "hf")
    local_roots: Sequence[Path | str] = ()
    hf_mode: str = "stream"
    cache: LayerCache | None = None
    workers: int = 1
    max_input_pixels: int = gee.MAX_TILE_INPUT_PIXELS
    verbose: bool = True
    synthetic: bool = False
    seed: int = 1


@dataclass
class VariableData:
    spec: VarSpec
    values: np.ndarray | None
    origin: str = ""
    notes: list[str] = field(default_factory=list)
    error: str = ""
    shares: dict[int, np.ndarray] | None = None
    synthetic: bool = False

    @property
    def ok(self) -> bool:
        return self.values is not None


def _kw(ctx: LoadContext) -> dict:
    return {"verbose": ctx.verbose, "max_input_pixels": ctx.max_input_pixels, "workers": ctx.workers}


def _file(spec: VarSpec, ctx: LoadContext, settings: Mapping | None = None) -> VariableData:
    """A raster file, read onto the grid and converted to its unit."""
    src, origin = hf.raster_source(spec.path, ctx.order, ctx.local_roots, ctx.hf_mode)
    values = hf.read_raster_to_grid(src, ctx.grid, spec.resample, scale=spec.scale,
                                    nodata=spec.params.get("nodata", ()), settings=settings,
                                    blank=spec.params.get("blank"))
    return VariableData(spec, values + spec.params.get("offset", 0.0), origin)


def _gee(spec: VarSpec, ctx: LoadContext, settings: Mapping | None = None) -> VariableData:
    """A single Earth Engine image, cached under its id, asset, parameters and settings."""
    name = _cache_name(spec, per_pixel.name(**settings) if settings else "")
    fetch = lambda: {"v": gee.load_gee_image(spec, ctx.grid, settings=settings, **_kw(ctx))}
    return VariableData(spec, gee.cached_arrays(ctx.cache, name, fetch, ctx.verbose)["v"], _gee_origin(ctx))


# ---- Named derivation steps (VarSpec.derive) that need more than one image or file ----
def _gee_origin(ctx: LoadContext) -> str:
    return "gee (cache)" if ctx.cache is not None else "gee"


def _slope(spec: VarSpec, ctx: LoadContext) -> VariableData:
    # cached as "slope" so the index calculation and the audit share one extraction
    got = gee.cached_arrays(ctx.cache, "slope", lambda: {"slope": gee.load_slope(ctx.grid, **_kw(ctx))}, ctx.verbose)
    return VariableData(spec, got["slope"], _gee_origin(ctx))


def _soilgrids_0_30(spec: VarSpec, ctx: LoadContext) -> VariableData:
    var = spec.params["variable"]
    layers = []
    for d in TOPSOIL_LAYERS:
        got = gee.cached_arrays(ctx.cache, f"{var}_{d}",
                                lambda d=d: {"v": gee.load_soilgrids_band(ctx.grid, var, d, **_kw(ctx))}, ctx.verbose)
        layers.append(got["v"] * spec.scale)                                 # converted once
    return VariableData(spec, thickness_weighted(layers), _gee_origin(ctx))


def _class_shares(spec: VarSpec, ctx: LoadContext) -> VariableData:
    got = gee.cached_arrays(ctx.cache, "worldcover_shares",
                            lambda: {str(c): a for c, a in gee.load_worldcover_shares(ctx.grid, **_kw(ctx)).items()},
                            ctx.verbose)
    shares = {int(k): v for k, v in got.items()}
    stack = np.stack([shares[c] for c in WORLDCOVER_CODES])
    dominant = np.asarray(WORLDCOVER_CODES, dtype=float)[np.argmax(np.nan_to_num(stack, nan=-1.0), axis=0)]
    dominant[np.isnan(stack).all(axis=0)] = np.nan
    return VariableData(spec, dominant, _gee_origin(ctx), shares=shares)


def _hwsd_drainage(spec: VarSpec, ctx: LoadContext) -> VariableData:
    src, origin = hf.raster_source(spec.path, ctx.order, ctx.local_roots, ctx.hf_mode)
    db, _ = hf.resolve_file(spec.params["sqlite"], ctx.order, ctx.local_roots)
    smu = hf.read_raster_to_grid(src, ctx.grid, spec.resample)     # "mode": whole soil-unit ids, never averaged
    lookup = hf.hwsd_drainage_lookup(db)
    values = hf.drainage_from_smu(smu, lookup)
    note = f"{len(lookup):,} soil units with a drainage class in the attribute database"
    return VariableData(spec, values, origin, [note])


def _shapefile(spec: VarSpec, ctx: LoadContext):
    """The shapefile of `source` with the files that go with it, and where it came from."""
    stem = spec.path.rsplit(".", 1)[0]
    return hf.resolve_file(spec.path, ctx.order, ctx.local_roots,
                           siblings=[f"{stem}.{e}" for e in ("shx", "dbf", "prj", "cpg")])


def _distance_to_lines(spec: VarSpec, ctx: LoadContext) -> VariableData:
    shp, origin = _shapefile(spec, ctx)
    return VariableData(spec, hf.road_distance_km(shp, ctx.grid), origin)


def _line_density(spec: VarSpec, ctx: LoadContext) -> VariableData:
    shp, origin = _shapefile(spec, ctx)
    return VariableData(spec, hf.road_density(shp, ctx.grid), origin)


def _events_within(spec: VarSpec, ctx: LoadContext) -> VariableData:
    p = spec.params
    values = hf.events_within_km(spec.path, ctx.grid, p["radius_km"], p["first_year"], p["last_year"])
    return VariableData(spec, values, "remote")


def _points_within(spec: VarSpec, ctx: LoadContext) -> VariableData:
    return VariableData(spec, hf.points_within_km(spec.path, ctx.grid, spec.params["radius_km"]), "remote")


def _area_values(spec: VarSpec, ctx: LoadContext) -> VariableData:
    """Areas that each have one value in a table: every cell gets the value of the area at its centre.

    The table is a file in this repository or, with `values_inside`, a file inside a ZIP to download. The
    outlines are `source`, or with `source_inside` a file or folder inside its ZIP. GDAL reads both.
    """
    p = spec.params
    if "values_inside" in p:
        table = hf.inside_zip(p["values"], p["values_inside"])
    else:
        table = gee.REPO_ROOT / p["values"]
        if not table.exists():
            raise FileNotFoundError(f"{p['values']} is missing: run `uv run python scripts/pull_method.py`")
    import geopandas as gpd  # after the check: its message says what to run

    area, value = p.get("values_columns", ("area_id", "value"))
    rows = gpd.read_file(table, columns=[area, value])              # GDAL reads every CSV column as text
    values = {name: float(number) for name, number in zip(rows[area], rows[value], strict=True)}
    remote = spec.path.startswith(hf.REMOTE_PREFIXES)
    if "source_inside" in p:
        polygons = hf.inside_zip(spec.path, p["source_inside"])
    else:
        polygons = hf.fetch_once(spec.path) if remote else spec.path
    on_grid, matched = hf.area_values_to_grid(polygons, p["key"], values, ctx.grid)
    return VariableData(spec, on_grid * spec.scale, "remote (cache/files)" if remote else "local",
                        [f"{matched} areas with a value over this grid"])


MONTH_LENGTHS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def thermal_season(monthly, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """(mean temperature of the warm days, number of warm days) from 12 monthly means shaped (12, ...).

    Each day is a straight line between mid-month points, December wrapping to January, as in the evidence
    repository's reference code. A warm day is at or above `threshold`. With no warm day the mean is NaN and the
    count 0; a missing month makes both NaN.
    """
    monthly = np.asarray(monthly, dtype=float)
    lengths = np.array(MONTH_LENGTHS)
    centres = np.cumsum([0, *lengths[:-1]]) + (lengths + 1) / 2
    xp = np.concatenate([[centres[-1] - 365], centres, [centres[0] + 365]])
    # Interpolation is linear in the monthly values, so a month's weight on each day is its unit vector interpolated.
    wrapped = np.eye(12)[[11, *range(12), 0]]      # December before January, January after December
    weights = np.stack([np.interp(np.arange(1, 366), xp, wrapped[:, m]) for m in range(12)], axis=1)
    days = np.zeros(monthly.shape[1:])
    total = np.zeros(monthly.shape[1:])
    for w in weights:                              # one day at a time keeps memory to a few grids
        t = np.tensordot(w, monthly, axes=1)
        warm = t >= threshold
        days += warm
        total += np.where(warm, t, 0.0)
    known = ~np.isnan(monthly).any(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(known & (days > 0), total / days, np.nan)
    return mean, np.where(known, days, np.nan)


def extraterrestrial_radiation(latitude: np.ndarray, day: int) -> np.ndarray:
    """Ra in MJ m-2 day-1 on one day of the year (FAO-56, equations 21 to 25)."""
    phi = np.radians(latitude)
    dr = 1 + 0.033 * np.cos(2 * np.pi * day / 365)
    delta = 0.409 * np.sin(2 * np.pi * day / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def hargreaves(tasmax: np.ndarray, tasmin: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Annual reference evapotranspiration in mm from 12 monthly mean maximum and minimum temperatures (degC),
    shaped (12, rows, cols), by Hargreaves (FAO-56 equation 52) on the middle day of each month. Hand-written:
    no library the runtime uses has it. `latitude` is per row."""
    total = np.zeros(tasmax.shape[1:])
    first_day = 1
    for m, length in enumerate(MONTH_LENGTHS):
        ra = extraterrestrial_radiation(latitude, first_day + length // 2)[:, None]
        tmean = (tasmax[m] + tasmin[m]) / 2
        total += length * 0.0023 * (tmean + 17.8) * np.sqrt(np.clip(tasmax[m] - tasmin[m], 0, None)) * 0.408 * ra
        first_day += length
    return total


def _thermal_season(spec: VarSpec, ctx: LoadContext) -> VariableData:
    """The warm season's mean temperature or length (`output`), from 12 monthly files ({month} is 01 to 12)."""
    threshold = spec.params["threshold"]

    def fetch():
        months = []
        for m in range(1, 13):
            src, _ = hf.raster_source(spec.path.replace("{month}", f"{m:02d}"), ctx.order, ctx.local_roots, ctx.hf_mode)
            months.append(hf.read_raster_to_grid(src, ctx.grid, spec.resample, scale=spec.scale,
                                                 nodata=spec.params.get("nodata", ())))
        mean, days = thermal_season(np.stack(months) + spec.params.get("offset", 0.0), threshold)
        return {"mean": mean, "days": days}

    # one name for both outputs, so the twelve months are read once
    name = "".join(c if c.isalnum() or c in ".-" else "_" for c in f"thermal_season_{threshold}_{spec.path}")[-120:]
    got = gee.cached_arrays(ctx.cache, name, fetch, ctx.verbose)
    return VariableData(spec, got[spec.params["output"]], "remote (cache/files)",
                        [f"from 12 monthly means: days at or above {threshold} degC"])


def _aridity_change(spec: VarSpec, ctx: LoadContext) -> VariableData:
    """A future aridity index: today's (`source`) times the change of rainfall over Hargreaves evapotranspiration
    from `past` to `future`, each [annual rainfall, monthly maximum, monthly minimum temperature] of CHELSA."""
    def read(path: str, scale: float, offset: float = 0.0, nodata=()) -> np.ndarray:
        src, _ = hf.raster_source(path, ctx.order, ctx.local_roots, ctx.hf_mode)
        return hf.read_raster_to_grid(src, ctx.grid, spec.resample, scale=scale, nodata=nodata) + offset

    def ratio(rain: str, tasmax: str, tasmin: str) -> np.ndarray:
        def months(path: str) -> np.ndarray:
            with ThreadPoolExecutor(max_workers=12) as pool:        # the twelve files at once
                return np.stack(list(pool.map(lambda m: read(path.replace("{month}", f"{m:02d}"), 0.1, -273.15),
                                              range(1, 13))))
        return read(rain, 0.1) / hargreaves(months(tasmax), months(tasmin), ctx.grid.cell_centres()[1])

    fetch = lambda: {"v": read(spec.path, spec.scale, nodata=spec.params.get("nodata", ())) * ratio(*spec.params["future"]) / ratio(*spec.params["past"])}
    name = "".join(c if c.isalnum() or c in ".-" else "_" for c in f"aridity_change_{spec.params['future'][0]}")[-120:]
    got = gee.cached_arrays(ctx.cache, name, fetch, ctx.verbose)
    return VariableData(spec, got["v"], "remote (cache/files)",
                        ["today's aridity x the change of rainfall over Hargreaves evapotranspiration"])


def _zarr(spec: VarSpec, ctx: LoadContext) -> VariableData:
    name = _cache_name(spec)
    fetch = lambda: {"v": zarr_store.STEPS[spec.derive](spec, ctx.grid)}
    got = gee.cached_arrays(ctx.cache, name, fetch, ctx.verbose)
    return VariableData(spec, got["v"], "remote (cache)" if ctx.cache is not None else "remote")


def _cache_name(spec: VarSpec, extra: str = "") -> str:
    """A name for a cached layer that changes whenever its data or its settings do."""
    parts = [spec.id, spec.band or "", *(str(v or "latest") for v in spec.params.values()), extra, spec.path]
    return "".join(c if c.isalnum() or c in ".-" else "_" for c in "_".join(parts))[-120:]


# A step named here replaces the plain read; any other derive value is an image step in gee.IMAGE_STEPS.
_STEPS = {
    "slope": _slope, "soilgrids_0_30": _soilgrids_0_30, "class_shares": _class_shares,
    "hwsd_drainage": _hwsd_drainage, "distance_to_lines": _distance_to_lines,
    "line_density": _line_density,
    "events_within": _events_within, "points_within": _points_within, "area_values": _area_values,
    "thermal_season": _thermal_season, "aridity_change": _aridity_change,
    **dict.fromkeys(zarr_store.STEPS, _zarr),
}
_SOURCES = {FILE: _file, GEE: _gee}
STEP_NAMES = {*_STEPS, *gee.IMAGE_STEPS}        # includes None: read the source as it is


def keeps_its_pixels(spec: VarSpec) -> bool:
    """Whether limits can be applied to the variable's own pixels: an Earth Engine image, or a raster read as it is."""
    return (spec.source == GEE and spec.derive in gee.IMAGE_STEPS) or (spec.source == FILE and spec.derive is None)


def load_variable(spec: VarSpec, ctx: LoadContext, *, above: float | None = None, below: float | None = None,
                  curve: Mapping | None = None) -> VariableData:
    """Load one variable. Returns the values and where they came from, or the reason it could not be loaded.

    `above`, `below` and `curve`: see per_pixel.py. A variable worked out on the grid has no pixels of its
    own left, so they are applied to its grid cells and a note says so.
    """
    settings = {k: v for k, v in (("above", above), ("below", below), ("curve", curve)) if v is not None}
    if ctx.synthetic:
        values = synthetic_variable(spec, ctx.grid, ctx.seed)
        if settings:
            values = per_pixel.on_array(values, **settings)
        return VariableData(spec, values, "synthetic", ["SYNTHETIC: a pipeline test, not real data"], synthetic=True)
    try:
        if spec.derive not in STEP_NAMES:      # a misspelt step must not fall back to a plain read
            raise ValueError(f"unknown derive step {spec.derive!r}; the steps are {', '.join(sorted(STEP_NAMES - {None}))}")
        if not settings:
            data = _STEPS.get(spec.derive, _SOURCES[spec.source])(spec, ctx)
        elif keeps_its_pixels(spec):
            data = _SOURCES[spec.source](spec, ctx, settings)
        else:
            data = _STEPS[spec.derive](spec, ctx)
            data.values = per_pixel.on_array(data.values, **settings)
            data.notes.append("the limits or curve were applied to grid cells, not to the data's own pixels")
    except Exception as exc:        # noqa: BLE001
        # Earth Engine raises its own exception types (not OSError or ValueError), and a failure of one variable
        # must be reported with its reason, not stop the notebook. Ctrl-C is not an Exception and still stops it.
        return VariableData(spec, None, error=f"{type(exc).__name__}: {exc}")
    shape = data.values.shape if data.values is not None else None
    if shape is not None and shape != ctx.grid.shape:
        return VariableData(spec, None, error=f"loaded {shape}, expected {ctx.grid.shape}")
    return data
