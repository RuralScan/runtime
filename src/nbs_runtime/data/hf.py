"""Reading file layers: from a local copy, a Hugging Face dataset (`hf://datasets/<owner>/<name>/<path>`) or any URL.

A file is looked for in the order the caller gives ("local", then "hf"). A local copy keeps the dataset's folder
layout (`raw/<dataset folder>/<file>`) under any root you list in `local_roots`. s3://, gs://, az:// and https://
paths are opened directly by GDAL.

Large global rasters are not downloaded whole. They are opened over HTTP with GDAL's /vsicurl/ and only the window
that covers the area is read (`stream`). If streaming does not work on a network, `download` fetches the whole file
once into the Hugging Face cache. Small files (the HWSD attribute database, the road shapefile) are always downloaded.

Nothing here decides an analytical rule: it finds a file, reads a window of it, and converts a soil-unit id or a
set of road lines into a value per cell.
"""
from __future__ import annotations

import math
import os
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import per_pixel
from ..grid import Grid

DEFAULT_REPO = "dagudelo30/nbs-ruralscan-data"
FILES_DIR = Path(__file__).resolve().parents[3] / "cache" / "files"      # whole files downloaded once
HF_PREFIX = "hf://datasets/"
REMOTE_PREFIXES = ("s3://", "gs://", "az://", "http://", "https://")


def split_hf(path: str) -> tuple[str | None, str]:
    """(repo, path inside it) for an hf://datasets/ path; (None, path) for anything else."""
    if not path.startswith(HF_PREFIX):
        return None, path
    owner, name, rel = path[len(HF_PREFIX):].split("/", 2)
    return f"{owner}/{name}", rel


# files a raster format cannot be read without. An ESRI BIL raster has no dimensions of its own: they are in the .hdr
SIDECARS = {".bil": (".hdr",)}


def sidecars_of(rel: str) -> list[str]:
    stem, dot, ext = rel.rpartition(".")
    return [f"{stem}{e}" for e in SIDECARS.get(f".{ext.lower()}", ())] if dot else []


class FileNotAvailable(FileNotFoundError):
    """A file was not found in any of the places it was looked for."""


def hf_token() -> str | None:
    """A Hugging Face token from the HF_TOKEN environment variable or the .env file, if there is one."""
    from .gee import REPO_ROOT, read_env_file

    token = os.environ.get("HF_TOKEN") or read_env_file(REPO_ROOT / ".env").get("HF_TOKEN")
    return token.strip() if token and token.strip() else None


def hf_url(rel: str, repo: str = DEFAULT_REPO) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{rel}"


def find_local(rel: str, local_roots: Sequence[Path | str]) -> Path | None:
    """A local copy of a dataset file. Tries `<root>/<rel>` and, for `raw/...`, also `<root>/...` without `raw`."""
    variants = [Path(rel)]
    if rel.startswith("raw/"):
        variants.append(Path(rel[len("raw/"):]))
    for root in local_roots:
        for v in variants:
            p = Path(root) / v
            if p.exists():
                return p
    return None


def download(rel: str, repo: str = DEFAULT_REPO) -> Path:
    """Download one file of the dataset into the Hugging Face cache (once) and return its path."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("huggingface_hub is needed to download from the dataset: "
                          "python -m pip install huggingface_hub") from exc
    return Path(hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset"))


def resolve_file(path: str, order: Sequence[str] = ("local", "hf"), local_roots: Sequence[Path | str] = (),
                 siblings: Sequence[str] = ()) -> tuple[Path, str]:
    """A file on disk, local first and then downloaded. `siblings` are companion files kept next to it.

    Returns (path, origin) with origin "local" or "hf-download".
    """
    repo, rel = split_hf(path)
    siblings = [split_hf(s)[1] for s in siblings]
    problems = []
    for where in order:
        if where == "local":
            found = find_local(rel, local_roots)
            missing = [s for s in siblings if find_local(s, local_roots) is None]    # a shapefile needs .shx, .dbf, ...
            if found and not missing:
                return found, "local"
            problems.append(f"local copy of {rel} is missing {missing}" if found else
                            f"{rel} not found under {[str(r) for r in local_roots] or 'any local root'}")
        elif where == "hf" and repo:
            try:
                got = download(rel, repo)
                for s in siblings:
                    download(s, repo)
                return got, "hf-download"
            except (ImportError, OSError) as exc:
                problems.append(f"could not download {rel} from {repo}: {exc}")
    raise FileNotAvailable("; ".join(problems) or f"{rel}: no place to look in (order={tuple(order)})")


def raster_source(path: str, order: Sequence[str] = ("local", "hf"), local_roots: Sequence[Path | str] = (),
                  mode: str = "stream") -> tuple[str, str]:
    """What rasterio should open for a raster, and where it came from.

    A full URL (s3://, gs://, https://, ...) is opened as is. Otherwise as resolve_file, except that `stream` reads
    only the needed window of a Hugging Face file over HTTP instead of downloading it. Companion files come along.
    """
    if mode not in ("stream", "download"):
        raise ValueError("mode must be 'stream' or 'download'")
    if path.startswith(REMOTE_PREFIXES):             # rasterio opens these itself and reads only the window
        return path, "remote"
    repo, rel = split_hf(path)
    stream = mode == "stream" and repo and "hf" in order
    try:
        found, origin = resolve_file(path, [o for o in order if not (stream and o == "hf")], local_roots,
                                     sidecars_of(path))
        return str(found), origin
    except FileNotAvailable:
        if stream:
            return "/vsicurl/" + hf_url(rel, repo), "hf-stream"
        raise


def check_access(repo: str = DEFAULT_REPO, rel: str = "raw/hwsd_v2/HWSD2.hdr", timeout: float = 20.0) -> str:
    """A quick check that the dataset is reachable from this machine. Returns a one-line verdict."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(hf_url(rel, repo), method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return f"reachable: HTTP {r.status} for {rel}"
    except urllib.error.HTTPError as exc:
        return f"the server answered HTTP {exc.code} for {rel}: check the repo name and that the file exists"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return f"not reachable from this machine ({exc}); try HF_MODE = 'download' or check the network/proxy"


# ------------------------------------------------------------------ rasters
def read_raster_to_grid(source: str, grid: Grid, resampling: str = "average", scale: float = 1.0,
                        nodata: Sequence[float] = (), settings: Mapping[str, Any] | None = None,
                        blank: float | None = None) -> np.ndarray:
    """The values of a raster over the grid, as a (rows, columns) array with NaN where there is no data.

    Only the part of the raster under the grid is read. `average` is for continuous values (it averages the
    fine cells under each grid cell), `mode` and `nearest` keep whole class codes. `scale` multiplies the
    result once (for example 0.0001 for the aridity index).

    `settings` (per_pixel.py) are applied to the raster's own pixels, which are then averaged.
    `blank` is the value of the pixels the file marks as no data, when that means none of the thing measured.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds

    method = Resampling[resampling]          # rasterio's names: average, mode, nearest, bilinear, max, ...
    minx, _, _, maxy = grid.bbox
    r = grid.resolution_deg
    dst_transform = Affine(r, 0.0, minx, 0.0, -r, maxy)
    dst = np.full(grid.shape, np.nan, dtype=np.float32)
    env = {"CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.bil,.hdr,.stx", "GDAL_HTTP_MAX_RETRY": "3",
           "GDAL_HTTP_RETRY_DELAY": "2"}
    if source.lower().endswith((".tif", ".tiff")):
        # skip the directory listing: a GeoTIFF is one file. Not for formats with companion files (a .bil needs its
        # .hdr), which GDAL can only find when it is allowed to look next to the file.
        env["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    token = hf_token()
    if token and source.startswith("/vsicurl/"):                       # a private dataset
        env["GDAL_HTTP_HEADERS"] = f"Authorization: Bearer {token}"
    try:
        with rasterio.Env(**env), rasterio.open(source) as src:
            src_nodata = src.nodata
            if settings or blank is not None:
                crs = src.crs or "EPSG:4326"
                # one pixel more on every side, so the cells at the edge see all the pixels they overlap
                window = from_bounds(*transform_bounds("EPSG:4326", crs, *grid.bbox), src.transform)
                window = Window(math.floor(window.col_off) - 1, math.floor(window.row_off) - 1,
                                math.ceil(window.width) + 3, math.ceil(window.height) + 3)
                fine = src.read(1, window=window, boundless=True, masked=True).astype(float)
                fine = fine.filled(np.nan if blank is None else blank) * scale
                for value in nodata:
                    fine[np.isclose(fine, value * scale)] = np.nan
                if settings:
                    fine, method = per_pixel.on_array(fine, **settings), Resampling.average
                reproject(
                    source=fine, destination=dst,
                    src_transform=src.window_transform(window), src_crs=crs, src_nodata=np.nan,
                    dst_transform=dst_transform, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=method,
                )
                return dst.astype(float)
            reproject(
                source=rasterio.band(src, 1), destination=dst, dst_transform=dst_transform, dst_crs="EPSG:4326",
                src_crs=src.crs or "EPSG:4326", src_nodata=src_nodata, dst_nodata=np.nan, resampling=method,
            )
    except OSError as exc:
        if source.startswith("/vsicurl/"):
            raise OSError(f"could not read {source} over HTTP: {exc}. Check the network, or set HF_MODE = 'download' "
                          "to fetch the file once instead.") from exc
        raise
    out = dst.astype(float)
    for value in nodata:
        out[np.isclose(out, value)] = np.nan
    if src_nodata is not None and not np.isnan(src_nodata):
        out[np.isclose(out, src_nodata)] = np.nan
    return out * scale


# ------------------------------------------------------------------ HWSD v2 drainage
def hwsd_drainage_lookup(sqlite_path: Path | str) -> dict[int, float]:
    """{soil-unit id: drainage code} taking the dominant soil (largest SHARE) of each unit.

    HWSD2_SMU.DRAINAGE stores a text symbol; the numeric code is in D_DRAINAGE. In the official file the columns of
    that table are labelled the other way round (the one called SYMBOL holds the number), so the two columns are
    read by what they contain, not by their names.
    """
    con = sqlite3.connect(str(sqlite_path))
    try:
        cur = con.cursor()
        cur.execute("SELECT * FROM D_DRAINAGE")
        pairs = cur.fetchall()
        cur.execute("SELECT HWSD2_SMU_ID, DRAINAGE, SHARE FROM HWSD2_SMU")
        smu_rows = cur.fetchall()
    finally:
        con.close()

    def number(x: Any) -> float | None:
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    symbol_to_code: dict[Any, float] = {}
    for a, b, *_ in pairs:
        if number(b) is not None and number(a) is None:
            symbol_to_code[a] = float(b)
        elif number(a) is not None and number(b) is None:
            symbol_to_code[b] = float(a)
    best: dict[int, float] = {}
    out: dict[int, float] = {}
    for smu_id, symbol, share in smu_rows:
        code = symbol_to_code.get(symbol)
        if code is None or smu_id is None:
            continue
        s = share or 0
        if int(smu_id) not in best or s > best[int(smu_id)]:
            best[int(smu_id)] = s
            out[int(smu_id)] = code
    return out


def drainage_from_smu(smu: np.ndarray, lookup: dict[int, float]) -> np.ndarray:
    """Replace each soil-unit id by its drainage code. Ids with no entry stay unknown (NaN)."""
    out = np.full(smu.shape, np.nan)
    valid = np.isfinite(smu) & (smu >= 0)
    if not valid.any() or not lookup:
        return out
    ids = smu[valid].astype(np.int64)
    table = np.full(int(max(ids.max(), max(lookup))) + 1, np.nan)
    for k, v in lookup.items():
        table[k] = v
    out[valid] = table[ids]
    return out


# ------------------------------------------------------------------ roads
def utm_epsg(lon: float, lat: float) -> int:
    """The WGS 84 / UTM zone covering a point (north 326xx, south 327xx)."""
    zone = math.floor((lon + 180.0) / 6.0) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


def _cell_centres_m(grid: Grid, epsg: int):
    """The cell centres as points in a metric projection, row by row."""
    import geopandas as gpd

    lon, lat = grid.cell_centres()
    xs, ys = np.meshgrid(lon, lat)
    return gpd.GeoSeries(gpd.points_from_xy(xs.ravel(), ys.ravel()), crs="EPSG:4326").to_crs(epsg=epsg).values


def _count_within_km(lon, lat, grid: Grid, radius_km: float) -> np.ndarray:
    """How many of the points are within `radius_km` of each cell centre."""
    import geopandas as gpd
    from shapely.strtree import STRtree

    minx, miny, maxx, maxy = grid.bbox
    pad = radius_km / 100 + 0.1                                   # degrees, more than the radius anywhere
    near = (lon >= minx - pad) & (lon <= maxx + pad) & (lat >= miny - pad) & (lat <= maxy + pad)
    epsg = utm_epsg((minx + maxx) / 2, (miny + maxy) / 2)
    points = gpd.GeoSeries(gpd.points_from_xy(lon[near], lat[near]), crs="EPSG:4326").to_crs(epsg=epsg)
    cells, _ = STRtree(points.values).query(_cell_centres_m(grid, epsg), predicate="dwithin", distance=radius_km * 1000)
    return np.bincount(cells, minlength=grid.width * grid.height).reshape(grid.shape).astype(float)


def events_within_km(table: str, grid: Grid, radius_km: float, first_year: int, last_year: int) -> np.ndarray:
    """Located events a year within `radius_km` of each cell centre, from a UCDP-style table.

    Events placed only to a province or coarser (`where_prec` 4 and up) are left out: they sit on the
    province's centre, not where they happened.
    """
    import pandas as pd

    events = pd.read_csv(table, usecols=["year", "where_prec", "latitude", "longitude"])
    events = events[events.year.between(first_year, last_year) & (events.where_prec <= 3)]
    counts = _count_within_km(events.longitude.to_numpy(), events.latitude.to_numpy(), grid, radius_km)
    return counts / (last_year - first_year + 1)


def points_within_km(path: str, grid: Grid, radius_km: float) -> np.ndarray:
    """How many mapped points (volcanoes, for example) are within `radius_km` of each cell centre."""
    import geopandas as gpd

    points = gpd.read_file(path).geometry
    return _count_within_km(points.x.to_numpy(), points.y.to_numpy(), grid, radius_km)


def road_distance_km(shapefile: Path | str, grid: Grid, pad_deg: float = 0.5,
                     fclasses: Sequence[str] | None = None) -> np.ndarray:
    """Distance from each cell centre to the nearest road line, in km, measured in a local metric projection.

    Roads up to `pad_deg` outside the grid are used, so cells at the edge see the roads just beyond it.
    `fclasses` keeps only some road classes (for example ["primary", "secondary"]); None keeps all.
    """
    import geopandas as gpd
    from shapely.strtree import STRtree

    minx, miny, maxx, maxy = grid.bbox
    roads = gpd.read_file(str(shapefile), bbox=(minx - pad_deg, miny - pad_deg, maxx + pad_deg, maxy + pad_deg))
    if fclasses is not None and "fclass" in roads.columns:
        roads = roads[roads["fclass"].isin(list(fclasses))]
    if roads.empty:
        raise ValueError(f"no road lines near this area in {shapefile}: check the file covers it")
    epsg = utm_epsg((minx + maxx) / 2, (miny + maxy) / 2)
    roads_m = roads.to_crs(epsg=epsg)
    tree = STRtree(roads_m.geometry.values)
    _, dist = tree.query_nearest(_cell_centres_m(grid, epsg), return_distance=True, all_matches=False)
    return (np.asarray(dist, dtype=float) / 1000.0).reshape(grid.shape)


def road_density(shapefile: Path | str, grid: Grid, piece_deg: float = 0.0005) -> np.ndarray:
    """Km of road line per km2 of each cell. The lines are cut into pieces of about 50 m (`piece_deg`) and each
    piece's length is added to the cell its middle falls in, so a piece rarely straddles two cells."""
    import geopandas as gpd
    import shapely

    roads = gpd.read_file(str(shapefile), bbox=grid.bbox).explode()
    if roads.empty:
        raise ValueError(f"no road lines in this area in {shapefile}: check the file covers it")
    coordinates, line = shapely.get_coordinates(shapely.segmentize(roads.geometry.values, piece_deg),
                                                return_index=True)
    same_line = line[1:] == line[:-1]
    start, end = coordinates[:-1][same_line], coordinates[1:][same_line]
    lon, lat = ((start + end) / 2).T
    step = end - start
    km = np.hypot(step[:, 0] * 111.32 * np.cos(np.radians(lat)), step[:, 1] * 110.57)
    size, _, west, _, _, north = grid.crs_transform
    row, col = ((north - lat) / size).astype(int), ((lon - west) / size).astype(int)
    inside = (row >= 0) & (row < grid.shape[0]) & (col >= 0) & (col < grid.shape[1])
    total = np.zeros(grid.shape)
    np.add.at(total, (row[inside], col[inside]), km[inside])
    return total / grid.cell_area_km2()[:, None]


def fetch_once(url: str, folder: Path | str = FILES_DIR) -> Path:
    """Download a file the first time it is asked for, and return where it is kept (cache/files/)."""
    import urllib.parse
    import urllib.request

    target = Path(folder) / Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    if not target.exists():
        print(f"  downloading {target.name} into {target.parent} (once)")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp, _ = urllib.request.urlretrieve(url, target.with_name(target.name + ".tmp"))
        Path(tmp).replace(target)                                # never leave a half-written file
    return target


def inside_zip(url: str, inside: str) -> str:
    """GDAL's path to a file or folder inside a ZIP downloaded once: /vsizip/<the ZIP>/<inside>."""
    return f"/vsizip/{fetch_once(url).as_posix()}/{inside}"


def area_values_to_grid(polygons: Path | str, key: str, values: Mapping[str, float],
                        grid: Grid) -> tuple[np.ndarray, int]:
    """Each cell gets the value of the area that holds its centre, and how many areas had a value.

    `polygons` is a vector file (inside a ZIP: `inside_zip`), `key` the field that names each area and
    `values` {area name: value}. A cell outside every area, or in an area without a value, stays NaN: it is
    never filled from a neighbour.
    """
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    areas = gpd.read_file(polygons, bbox=tuple(grid.bbox), columns=[key])
    areas = areas[areas[key].isin(values) & ~areas.geometry.isna()]
    out = np.full(grid.shape, np.nan)                            # float64: a value on a class limit must stay on it
    if len(areas):
        rasterize(((geometry, float(values[name])) for geometry, name in zip(areas.geometry, areas[key], strict=True)),
                  out=out, transform=Affine(*grid.crs_transform))
    return out, len(areas)
