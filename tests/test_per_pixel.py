import numpy as np
import pytest

from nbs_runtime import per_pixel
from nbs_runtime.grid import Grid

GRID = Grid.from_bbox((-72.5, 18.5, -72.4, 18.6), 5000)


def test_limits_give_one_outside_and_zero_inside_and_unknown_stays_unknown():
    depth = np.array([0.0, 0.5, 2.0, np.nan])
    assert np.array_equal(per_pixel.on_array(depth, above=0.5), [0, 0, 1, np.nan], equal_nan=True)
    assert np.array_equal(per_pixel.on_array(depth, below=0.5), [1, 0, 0, np.nan], equal_nan=True)
    assert np.array_equal(per_pixel.on_array(depth, below=0.5, above=1), [1, 0, 1, np.nan], equal_nan=True)


SLOPE_CURVE = {"x": [2.5, 35.0], "score": [1.0, 0.0], "unit": "percent"}      # other keys are ignored


def test_a_curve_gives_the_score_and_is_flat_beyond_its_ends():
    slope = np.array([0.0, 2.5, 18.75, 35.0, 60.0, np.nan])
    assert np.allclose(per_pixel.on_array(slope, curve=SLOPE_CURVE), [1, 1, 0.5, 0, 0, np.nan], equal_nan=True)


def test_with_a_curve_and_a_limit_the_land_outside_the_limit_is_left_out_of_the_score():
    slope = np.array([2.5, 18.75, 30.0, 60.0])
    scored = per_pixel.on_array(slope, curve=SLOPE_CURVE, above=25)
    assert np.allclose(scored, [1, 0.5, np.nan, np.nan], equal_nan=True)
    assert np.nanmean(scored) == pytest.approx(0.75)                       # the score of what is left
    assert np.mean(per_pixel.on_array(slope, above=25)) == pytest.approx(0.5)     # and half the land is ruled out


def test_each_combination_has_its_own_cache_name():
    names = {per_pixel.name(**settings) for settings in (
        {"above": 0.5}, {"above": 1}, {"below": 0.5}, {"above": 0.5, "below": 0.1},
        {"curve": SLOPE_CURVE}, {"curve": SLOPE_CURVE, "above": 25})}
    assert len(names) == 6


def test_a_narrow_flood_shows_when_the_test_comes_before_the_average(tmp_path):
    pytest.importorskip("rasterio")
    import rasterio
    from rasterio.transform import from_origin

    from nbs_runtime.data import hf

    # 100 x 100 fine pixels over a grid of 2 x 2 cells: a strip a tenth of the width is under 2 m of water
    minx, miny, maxx, maxy = GRID.bbox
    depth = np.zeros((100, 100), dtype="float32")
    depth[:, :10] = 2.0
    path = tmp_path / "depth.tif"
    with rasterio.open(path, "w", driver="GTiff", height=100, width=100, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(minx, maxy, (maxx - minx) / 100, (maxy - miny) / 100)) as file:
        file.write(depth, 1)
    mean_depth = hf.read_raster_to_grid(str(path), GRID)
    share = hf.read_raster_to_grid(str(path), GRID, per_pixel_settings={"above": 0.5})
    assert np.nanmax(mean_depth) < 0.5                    # averaged first, no cell reaches 0.5 m
    assert np.nanmax(share) == pytest.approx(0.2, abs=0.03)        # tested first, a fifth of the west cells floods
