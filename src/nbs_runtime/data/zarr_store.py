"""Daily or monthly data in a Zarr store, summed up per pixel and put on the grid. Only the part needed is read."""
import numpy as np

from ..grid import Grid
from ..variables import VarSpec


def _read(spec: VarSpec, grid: Grid):
    """The variable over the grid, one cell wider on every side, from `first_year` to `last_year`."""
    import xarray as xr

    store = xr.open_zarr(spec.path, consolidated=True, chunks=None).sortby("lat", ascending=False)
    step = abs(float(store.lon[1] - store.lon[0]))
    minx, miny, maxx, maxy = grid.bbox
    years = slice(str(spec.params["first_year"]), str(spec.params["last_year"]))
    return store[spec.band].sel(time=years, lat=slice(maxy + step, miny - step),
                                lon=slice(minx - step, maxx + step)).load() * spec.scale


def _to_grid(values, grid: Grid) -> np.ndarray:
    """A map on the store's own cells (north first), averaged onto the grid."""
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    step = abs(float(values.lon[1] - values.lon[0]))
    west, north = float(values.lon[0]) - step / 2, float(values.lat[0]) + step / 2
    minx, _, _, maxy = grid.bbox
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    reproject(source=values.values.astype(np.float32), destination=out,
              src_transform=Affine(step, 0, west, 0, -step, north), src_crs="EPSG:4326", src_nodata=np.nan,
              dst_transform=Affine(grid.resolution_deg, 0, minx, 0, -grid.resolution_deg, maxy),
              dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
    return out.astype(float)


def days_above(spec: VarSpec, grid: Grid) -> np.ndarray:
    """Days a year when the daily value is over `threshold`, averaged from `first_year` to `last_year`."""
    daily = _read(spec, grid)
    days = (daily > spec.params["threshold"]).groupby("time.year").sum("time").mean("year")
    return _to_grid(days.where(daily.notnull().any("time")), grid)


def dry_year_share(spec: VarSpec, grid: Grid) -> np.ndarray:
    """Rain in a 1-in-`dry_year` dry year as a share of a normal (median) year, from monthly totals."""
    yearly = _read(spec, grid).groupby("time.year").sum("time", min_count=12)
    share = yearly.quantile(1 / spec.params["dry_year"], "year") / yearly.median("year")
    return _to_grid(share, grid)


STEPS = {"days_above": days_above, "dry_year_share": dry_year_share}
