"""The output grid every layer is placed on, defined once from the AOI and the resolution.

Same convention as the earlier prototype (a grid in degrees, cell size = resolution_m / 111,320),
so shapes match what was already validated against real pulls: Haiti at 5 km is 47 rows by 65 columns.
The grid is north-up: row 0 is the northern edge. Its east and south edges are rounded out to whole cells, so
`bbox` is the grid's own extent; `transform` is the one definition of the cells.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .aoi import AOI
from .variables import METRES_PER_DEGREE


@dataclass(frozen=True)
class Grid:
    bbox: tuple[float, float, float, float]
    resolution_m: int
    resolution_deg: float
    width: int
    height: int

    @classmethod
    def from_bbox(cls, bbox: tuple[float, float, float, float], resolution_m: int) -> Grid:
        minx, miny, maxx, maxy = bbox
        res = resolution_m / METRES_PER_DEGREE
        width, height = max(1, math.ceil((maxx - minx) / res)), max(1, math.ceil((maxy - miny) / res))
        return cls((minx, maxy - height * res, minx + width * res, maxy), resolution_m, res, width, height)

    @classmethod
    def from_aoi(cls, aoi: AOI, resolution_m: int) -> Grid:
        bbox = aoi.resolved_bbox()
        if bbox is None:
            raise ValueError("the AOI has no bounding box to build a grid from")
        return cls.from_bbox(bbox, resolution_m)

    def window(self, row0: int, row1: int, col0: int, col1: int) -> Grid:
        """A sub-grid of whole cells, aligned to this grid: rows row0..row1, columns col0..col1."""
        minx, _, _, maxy = self.bbox
        r = self.resolution_deg
        return Grid(
            bbox=(minx + col0 * r, maxy - row1 * r, minx + col1 * r, maxy - row0 * r),
            resolution_m=self.resolution_m,
            resolution_deg=r,
            width=col1 - col0,
            height=row1 - row0,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def transform(self):
        """Where each cell is, in EPSG:4326 (rasterio's Affine)."""
        from rasterio.transform import from_origin

        return from_origin(self.bbox[0], self.bbox[3], self.resolution_deg, self.resolution_deg)

    @property
    def crs_transform(self) -> tuple[float, float, float, float, float, float]:
        """GDAL-style affine (x size, 0, x origin, 0, -y size, y origin), as Earth Engine expects."""
        return tuple(self.transform)[:6]

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) of the grid as drawn, for plotting."""
        minx, miny, maxx, maxy = self.bbox
        return (minx, maxx, miny, maxy)

    def template(self, values=None):
        """The grid as an xarray map (NaN, or `values` shaped like the grid), with its CRS and transform."""
        import rioxarray  # noqa: F401  registers the .rio accessor
        import xarray as xr

        lon, lat = self.cell_centres()
        data = np.full(self.shape, np.nan) if values is None else np.asarray(values)
        return (xr.DataArray(data, coords={"y": lat, "x": lon}, dims=("y", "x"))
                .rio.write_crs("EPSG:4326").rio.write_transform(self.transform))

    def cell_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Longitude (width,) and latitude (height,) of the cell centres, latitude descending."""
        minx, _, _, maxy = self.bbox
        r = self.resolution_deg
        lon = minx + (np.arange(self.width) + 0.5) * r
        lat = maxy - (np.arange(self.height) + 0.5) * r
        return lon, lat

    def mask(self, units) -> np.ndarray:
        """True for cells whose centre is inside any polygon of a GeoDataFrame in EPSG:4326."""
        from rasterio.features import geometry_mask

        return geometry_mask(units.geometry, out_shape=self.shape, transform=self.transform, invert=True)

    def cell_area_km2(self) -> np.ndarray:
        """Approximate area of each row of cells in km2 (shrinks with latitude), shape (height,)."""
        _, lat = self.cell_centres()
        side_km = self.resolution_m / 1000.0
        return side_km * side_km * np.cos(np.radians(lat))
