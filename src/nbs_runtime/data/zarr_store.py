"""Daily data in a Zarr store, summed up per pixel and put on the grid. Only the part needed is read."""
import numpy as np

from ..grid import Grid
from ..variables import VarSpec


def days_above(spec: VarSpec, grid: Grid) -> np.ndarray:
    """Days a year when the daily value is over `threshold`, averaged from `first_year` to `last_year`."""
    import xarray as xr
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    store = xr.open_zarr(spec.path, consolidated=True, chunks=None).sortby("lat", ascending=False)
    step = abs(float(store.lon[1] - store.lon[0]))
    minx, miny, maxx, maxy = grid.bbox
    years = slice(str(spec.params["first_year"]), str(spec.params["last_year"]))
    daily = store[spec.band].sel(time=years, lat=slice(maxy + step, miny - step),
                                 lon=slice(minx - step, maxx + step)).load() * spec.scale
    days = (daily > spec.params["threshold"]).groupby("time.year").sum("time").mean("year")
    days = days.where(daily.notnull().any("time"))

    west, north = float(days.lon[0]) - step / 2, float(days.lat[0]) + step / 2
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    reproject(source=days.values.astype(np.float32), destination=out,
              src_transform=Affine(step, 0, west, 0, -step, north), src_crs="EPSG:4326", src_nodata=np.nan,
              dst_transform=Affine(grid.resolution_deg, 0, minx, 0, -grid.resolution_deg, maxy),
              dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.average)
    return out.astype(float)
