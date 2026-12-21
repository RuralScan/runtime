"""Earth Engine adapter. Thin on purpose: no analytical rule lives here.

Each catalog variable read from Earth Engine (variables.py, source GEE) is built as one image, averaged to
the output grid in tiles and returned as a numpy array in its unit. Scale-dependent derivatives are taken at
the native resolution before averaging: slope is computed from the 30 m SRTM elevation and only then
averaged, never from a resampled elevation. Land cover is returned as the share of each WorldCover class in
every cell, so a change in the eligible classes never needs a new extraction.

Masked or missing values come back as NaN (unknown). Nothing is filled with a mean or a mode.

Requests are split into square blocks of the output grid so that a block reads at most MAX_TILE_INPUT_PIXELS
fine pixels (one request for a whole country exceeds Earth Engine's per-user memory); xee and dask read the
blocks in parallel. Lower it if a block still fails. Each layer can be saved in a LayerCache (cache.py) so it is
extracted once.

NOT TESTED OFFLINE: this module needs earthengine-api, xee and an authenticated session.
"""
from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from functools import cache
from pathlib import Path

import numpy as np

from .. import per_pixel
from ..grid import Grid
from ..rasters import TOPSOIL_LAYERS, WORLDCOVER_CODES
from ..variables import BY_ID, CATALOG, GEE, METRES_PER_DEGREE, VarSpec
from .cache import LayerCache

# Datasets are set in the variable registry (variables.py), not here.
SLOPE = BY_ID["slope"]
LAND_COVER = BY_ID["land_cover"]
SOILGRIDS = {v.params["variable"]: v for v in (BY_ID["soil_organic_carbon"], BY_ID["soil_ph"])}


def cache_assets(specs: Iterable[VarSpec] = CATALOG) -> dict[str, str]:
    """What is recorded in a cache key: the asset, band, derivation and parameters of each GEE variable.

    Change any of them (in config/variables.toml) and a new cache folder is used; nothing is overwritten.
    """
    return {v.id: f"{v.path} {v.band} {v.derive} {dict(v.params)}" for v in specs if v.source == GEE}


ASSET_IDS = cache_assets()
POLYGON_DRAW_M = 30.0                                # polygons are drawn at 30 m before averaging to the grid
MAX_PIXELS_PER_OUTPUT = 1024                         # Earth Engine's limit for reduceResolution
MAX_TILE_INPUT_PIXELS = 2_500_000                    # fine pixels one tile may read
MAX_TILE_CELLS = 256                                 # at most 256 x 256 output cells per tile


@cache
def _asset_scale_m(path: str, band: str | None) -> float:
    """The pixel size Earth Engine reports for an asset, in metres (one small request, remembered)."""
    import ee

    is_collection = ee.data.getAsset(path)["type"] == "IMAGE_COLLECTION"
    image = ee.ImageCollection(path).first() if is_collection else ee.Image(path)
    return float(image.select(band or 0).projection().nominalScale().getInfo())


def native_m(spec: VarSpec) -> float:
    """Native pixel size of a variable's source in metres, asked from Earth Engine."""
    if spec.derive in ("polygon_share", "polygon_value"):     # polygons have no pixels: they are drawn at a fixed size
        return float(spec.params.get("draw_m", POLYGON_DRAW_M))
    return _asset_scale_m(spec.path, spec.band)


def native_deg(spec: VarSpec) -> float:
    return native_m(spec) / METRES_PER_DEGREE


def soilgrids_band(variable: str, depth: str) -> str:
    """Band name for a SoilGrids mean prediction, for example soc_0-5cm_mean."""
    return f"{variable}_{depth}cm_mean"


def aggregation_stages(native_deg: float, target_deg: float, max_ratio: float = 32.0) -> list[float]:
    """Cell sizes of the successive mean-aggregations from the native grid up to the target.

    Earth Engine's reduceResolution accepts at most 1024 input pixels per output pixel (32 x 32), so
    a large jump (30 m to 5 km) is done in several stages. Each stage after the first is an exact integer
    multiple of the previous one, so the fine cells nest inside the output cells. Returns [] when no
    aggregation is needed.
    """
    if target_deg <= native_deg * 1.0001:
        return []
    ratio = target_deg / native_deg
    if ratio <= max_ratio:
        return [target_deg]
    n = math.ceil(math.log(ratio) / math.log(max_ratio))
    factor = math.ceil(ratio ** (1.0 / n))
    return [target_deg / factor**k for k in range(n - 1, -1, -1)]


def block_side(grid: Grid, native_deg: float, max_input_pixels: int = MAX_TILE_INPUT_PIXELS) -> int:
    """Cells on each side of a square block that reads at most `max_input_pixels` fine pixels: one request."""
    px_per_cell = max(1.0, (grid.resolution_deg / native_deg) ** 2)
    return int(max(1, min(MAX_TILE_CELLS, math.floor(math.sqrt(max_input_pixels / px_per_cell)))))


def n_blocks(grid: Grid, side: int) -> int:
    return math.ceil(grid.height / side) * math.ceil(grid.width / side)


REPO_ROOT = Path(__file__).resolve().parents[3]


def read_env_file(path: Path | str) -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file (comments and blank lines ignored, quotes stripped)."""
    p = Path(path)
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip("\"'")
    return out


def resolve_project(project: str | None = None, environ: Mapping[str, str] | None = None,
                    env_file: Path | str | None = None) -> str | None:
    """The Earth Engine project: the argument, else the EE_PROJECT environment variable, else .env."""
    environ = os.environ if environ is None else environ
    file_values = read_env_file(REPO_ROOT / ".env" if env_file is None else env_file)
    for candidate in (project, environ.get("EE_PROJECT"), file_values.get("EE_PROJECT")):
        if candidate and candidate.strip():
            return candidate.strip()
    return None


def init_ee(project: str | None = None, authenticate_if_needed: bool = True) -> str:
    """Start Earth Engine; authenticate once if this machine is not signed in. Returns the project used.

    The project id is never written in the code or in the notebook: pass it, set EE_PROJECT, or put
    EE_PROJECT=... in a .env file at the repository root (git ignores it).
    """
    proj = resolve_project(project)
    if proj is None:
        raise RuntimeError("No Earth Engine project. Put EE_PROJECT=your-project-id in a .env file at the "
                           "repository root (or set the EE_PROJECT environment variable).")
    import ee

    try:
        ee.Initialize(project=proj)
    except ee.EEException:
        if not authenticate_if_needed:
            raise
        ee.Authenticate()
        ee.Initialize(project=proj)
    return proj


def _aggregate(image, grid: Grid, native_deg: float):
    import ee

    minx, _, _, maxy = grid.bbox
    out = image
    for res in aggregation_stages(native_deg, grid.resolution_deg):
        out = out.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=MAX_PIXELS_PER_OUTPUT).reproject(
            crs="EPSG:4326", crsTransform=[res, 0, minx, 0, -res, maxy]
        )
    return out


def _fetch(image, grid: Grid, native_deg: float, label: str, verbose: bool = True,
           max_input_pixels: int = MAX_TILE_INPUT_PIXELS, workers: int = 1) -> dict[str, np.ndarray]:
    """An image on the grid, one array per band, read with xee in blocks of one request each, `workers` at once.

    Earth Engine limits how many requests one user can have open at once, so keep `workers` modest (4 is a
    reasonable start).
    """
    import ee
    import xarray as xr
    import xee  # noqa: F401  registers the "ee" backend
    from dask.diagnostics import ProgressBar

    side = block_side(grid, native_deg, max_input_pixels)
    ds = xr.open_dataset(ee.ImageCollection([image]), engine="ee", crs="EPSG:4326", crs_transform=grid.crs_transform,
                         shape_2d=(grid.width, grid.height), chunks={"time": 1, "y": side, "x": side})
    if verbose:
        print(f"  {label}: {n_blocks(grid, side)} block(s)")
    with ProgressBar() if verbose else nullcontext():
        ds = ds.isel(time=0, drop=True).compute(num_workers=workers)     # rows north first, as the grid
    return {str(name): ds[name].values.astype(float) for name in ds.data_vars}


def request_plan(specs: Iterable[VarSpec], grid: Grid,
                 max_input_pixels: int = MAX_TILE_INPUT_PIXELS) -> dict[str, int]:
    """How many Earth Engine requests loading these variables will make, before it starts.

    It asks Earth Engine for each layer's pixel size, so `init_ee` must have run first.
    """
    plan = {}
    for v in specs:
        if v.source != GEE:
            continue
        n = n_blocks(grid, block_side(grid, native_deg(v), max_input_pixels))
        plan[v.id] = n * (len(TOPSOIL_LAYERS) if v.derive == "soilgrids_0_30" else 1)
    plan["total"] = sum(plan.values())
    return plan


def load_slope(grid: Grid, verbose: bool = True, max_input_pixels: int = MAX_TILE_INPUT_PIXELS,
               workers: int = 1) -> np.ndarray:
    return load_gee_image(SLOPE, grid, verbose=verbose, max_input_pixels=max_input_pixels, workers=workers)


def load_soilgrids_band(grid: Grid, variable: str, depth: str, verbose: bool = True,
                        max_input_pixels: int = MAX_TILE_INPUT_PIXELS, workers: int = 1) -> np.ndarray:
    """One SoilGrids mean prediction at one depth, in the stored units (not yet converted)."""
    import ee

    spec = SOILGRIDS[variable]
    image = ee.Image(spec.path)
    band = soilgrids_band(variable, depth)
    _require_band(image, band, spec.path)
    res = native_deg(spec)
    img = _aggregate(image.select(band), grid, res)
    return next(iter(_fetch(img, grid, res, band, verbose, max_input_pixels, workers).values()))


def load_worldcover_shares(grid: Grid, verbose: bool = True, max_input_pixels: int = MAX_TILE_INPUT_PIXELS,
                           workers: int = 1) -> dict[int, np.ndarray]:
    """Share of fine cells in each WorldCover class, per output cell (one request per tile)."""
    import ee

    wc = ee.ImageCollection(LAND_COVER.path).first().select(LAND_COVER.band)
    bands = [wc.eq(code).rename(f"c{code}") for code in WORLDCOVER_CODES]     # masked pixels stay masked
    res = native_deg(LAND_COVER)
    img = _aggregate(ee.Image.cat(bands), grid, res)
    out = _fetch(img, grid, res, "land cover classes", verbose, max_input_pixels, workers)
    return {code: out[f"c{code}"] for code in WORLDCOVER_CODES}


# ---------------------------------------------------------------------------
# Single-image variables
# ---------------------------------------------------------------------------
def cached_arrays(cache: LayerCache | None, name: str, fetch, verbose: bool = True):
    """Read a layer from the cache, or fetch it and save it. `fetch` returns {name: array}."""
    if cache is not None:
        got = cache.get(name)
        if got is not None:
            if verbose:
                print(f"  {name}: from cache")
            return got
    arrays = fetch()
    if cache is not None:
        cache.put(name, arrays)
    return arrays


def _require_band(image, band: str, asset: str) -> None:
    import ee

    try:
        names = image.bandNames().getInfo()
    except ee.EEException as exc:
        raise ValueError(f"Earth Engine could not read {asset}: {exc}. Check the asset id, that it has an image "
                         "for what was asked, and that your project can read it.") from exc
    if band not in names:
        raise ValueError(f"band {band!r} is not in {asset}; its bands are {names}")


def load_image_band(grid: Grid, image, native_deg: float, label: str, verbose: bool = True,
                    max_input_pixels: int = MAX_TILE_INPUT_PIXELS, workers: int = 1) -> np.ndarray:
    """One band of an Earth Engine image, averaged to the grid in tiles. Masked pixels come back as NaN."""
    renamed = image.rename("v")
    return _fetch(_aggregate(renamed, grid, native_deg), grid, native_deg, label, verbose, max_input_pixels, workers)["v"]


def collection_years(asset: str) -> list[int]:
    """The years that have an image in a collection of annual composites (one cheap call to Earth Engine)."""
    from datetime import UTC, datetime

    import ee

    times = ee.ImageCollection(asset).aggregate_array("system:time_start").getInfo()
    return sorted({datetime.fromtimestamp(t / 1000, UTC).year for t in times})


# Named steps that build the image of a variable before it is averaged to the grid (VarSpec.derive).
def _plain(spec: VarSpec, grid: Grid):
    import ee

    img = ee.Image(spec.path)
    _require_band(img, spec.band, spec.path)
    return img.select(spec.band)


def _slope(spec: VarSpec, grid: Grid):
    import ee

    return ee.Terrain.slope(ee.Image(spec.path).select(spec.band))      # degrees, at the native scale


def _annual_composite(spec: VarSpec, grid: Grid):
    """One year of an annual collection. Without a `year` it is the latest year the asset has."""
    import ee

    years = collection_years(spec.path)
    if not years:
        raise ValueError(f"{spec.path} has no images")
    year = spec.params.get("year") or years[-1]
    if year not in years:
        raise ValueError(f"{spec.path} has no composite for {year}; it has {years[0]} to {years[-1]} ({years}). "
                         "Set VIIRS_YEAR to one of those years, or to None for the latest.")
    img = ee.ImageCollection(spec.path).filterDate(f"{year}-01-01", f"{year + 1}-01-01").first()
    _require_band(img, spec.band, spec.path)
    return img.select(spec.band)


def _annual_median(spec: VarSpec, grid: Grid):
    """Median of every image of one year in a collection (for example 16-day NDVI composites)."""
    import ee

    year = spec.params.get("year")
    if not year:
        raise ValueError(f"{spec.id}: add `year = ...` to its table in config/variables.toml")
    col = (ee.ImageCollection(spec.path).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .filterBounds(ee.Geometry.Rectangle(list(grid.bbox))).select(spec.band))
    if col.size().getInfo() == 0:
        raise ValueError(f"{spec.path} has no images for {year} over this area")
    return col.median().setDefaultProjection(col.first().projection())


def _polygon_share(spec: VarSpec, grid: Grid):
    """1 inside a designated polygon, 0 outside; averaged to the grid it becomes the share of each cell."""
    import ee

    fc = (ee.FeatureCollection(spec.path)
          .filter(ee.Filter.inList("STATUS", ["Designated", "Inscribed", "Established"]))
          .filterBounds(ee.Geometry.Rectangle(list(grid.bbox))))
    return (ee.Image.constant(0).byte().paint(fc, 1)
            .setDefaultProjection(ee.Projection("EPSG:4326").atScale(native_m(spec))))


def _polygon_value(spec: VarSpec, grid: Grid):
    """The number each polygon of a table carries in the field `band`. Outside the polygons there is no data."""
    import ee

    polygons = (ee.FeatureCollection(spec.path).filterBounds(ee.Geometry.Rectangle(list(grid.bbox)))
                .filter(ee.Filter.notNull([spec.band])))
    return (ee.Image().float().paint(polygons, spec.band)
            .setDefaultProjection(ee.Projection("EPSG:4326").atScale(native_m(spec))))


def _mosaic(spec: VarSpec, grid: Grid):
    """A collection stored as tiles, as one image. `blank` fills where no tile has data.

    `where` keeps only the images whose properties have the given values, for a collection that holds
    several scenarios. `without` names bands of the same tiles that flag pixels to leave out (permanent
    water, for example): a pixel is dropped where any of them is not 0, before `blank` fills the gaps.
    """
    import ee

    tiles = ee.ImageCollection(spec.path).filterBounds(ee.Geometry.Rectangle(list(grid.bbox)))
    for name, value in spec.params.get("where", {}).items():
        tiles = tiles.filter(ee.Filter.eq(name, value))
    _require_band(tiles.first(), spec.band, spec.path)
    band = tiles.select(spec.band)
    image = band.mosaic()
    for flag in spec.params.get("without", []):
        _require_band(tiles.first(), flag, spec.path)
        image = image.updateMask(tiles.select(flag).mosaic().unmask(0).eq(0))
    if "blank" in spec.params:
        image = image.unmask(spec.params["blank"])
    return image.setDefaultProjection(band.first().projection())      # a mosaic forgets its pixel grid


def _burned_share(spec: VarSpec, grid: Grid):
    import ee

    first_year, last_year = spec.params["first_year"], spec.params["last_year"]
    years = collection_years(spec.path)
    if first_year not in years or last_year not in years:
        raise ValueError(f"{spec.path} has {years[0]} to {years[-1]}; asked for {first_year} to {last_year}")
    _require_band(ee.ImageCollection(spec.path).first(), spec.band, spec.path)
    months = ee.ImageCollection(spec.path).select(spec.band)

    def burned_in(year):
        start = ee.Date.fromYMD(year, 1, 1)
        return months.filterDate(start, start.advance(1, "year")).max().unmask(0).gt(0)

    burned = ee.ImageCollection(ee.List.sequence(first_year, last_year).map(burned_in)).mean()
    return burned.setDefaultProjection(months.first().projection())


IMAGE_STEPS = {None: _plain, "slope": _slope, "annual_composite": _annual_composite,
               "annual_median": _annual_median, "polygon_share": _polygon_share,
               "polygon_value": _polygon_value, "mosaic": _mosaic, "burned_share": _burned_share}


def load_gee_image(spec: VarSpec, grid: Grid, settings: Mapping | None = None, **kw) -> np.ndarray:
    """Any single-band Earth Engine variable in its unit, averaged to the grid. `settings`: see per_pixel.py."""
    image = IMAGE_STEPS[spec.derive](spec, grid).multiply(spec.scale)
    if settings:
        image = per_pixel.on_image(image, **settings)
    return load_image_band(grid, image, native_deg(spec), spec.id, **kw)
