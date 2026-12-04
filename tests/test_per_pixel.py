import numpy as np
import pytest

from nbs_runtime import per_pixel, project_risk
from nbs_runtime.data.variables_loader import LoadContext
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
    share = hf.read_raster_to_grid(str(path), GRID, settings={"above": 0.5})
    assert np.nanmax(mean_depth) < 0.5                    # averaged first, no cell reaches 0.5 m
    assert np.nanmax(share) == pytest.approx(0.2, abs=0.03)        # tested first, a fifth of the west cells floods


def test_blank_turns_a_files_no_data_into_none_of_the_hazard(tmp_path):
    pytest.importorskip("rasterio")
    import rasterio
    from rasterio.transform import from_origin

    from nbs_runtime.data import hf

    # wind on the west half, and the file's no-data value (0) where no cyclone reaches
    minx, miny, maxx, maxy = GRID.bbox
    wind = np.zeros((100, 100), dtype="float32")
    wind[:, :50] = 40.0
    path = tmp_path / "wind.tif"
    with rasterio.open(path, "w", driver="GTiff", height=100, width=100, count=1, dtype="float32", crs="EPSG:4326",
                       nodata=0, transform=from_origin(minx, maxy, (maxx - minx) / 100, (maxy - miny) / 100)) as file:
        file.write(wind, 1)
    assert np.isnan(hf.read_raster_to_grid(str(path), GRID)).any()
    filled = hf.read_raster_to_grid(str(path), GRID, blank=0)
    assert not np.isnan(filled).any() and filled[0, 0] == pytest.approx(40) and filled[0, -1] == 0


def test_a_rule_is_checked_when_it_is_read(tmp_path):
    assert set(project_risk.read_rules()) <= set(project_risk.BY_ID)
    ok = 'action = "warn"\n'
    for text, message in (("[flood_hazard]\nabvoe = 1\nmin_share = 0.1\n" + ok, "above or below"),
                          ("[flood_hazard]\nabove = 1\n" + ok, "min_share"),
                          ("[flood_hazard]\nabove = 1\nmin_share = 0.1\n", "action and min_share"),
                          ('[flood_hazard]\nabove = 1\nmin_share = 0.1\naction = "drop"\n', "action is one of"),
                          ("[flood_hazard]\nabove = 1\nmin_share = 5\n" + ok, "from 0 to 1"),
                          ("[floods]\nabove = 1\nmin_share = 0.1\n" + ok, "not a variable")):
        path = tmp_path / "rules.toml"
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            project_risk.read_rules(path)


def test_a_cell_is_flagged_when_enough_of_it_fails_and_unknown_stays_unknown():
    ctx = LoadContext(GRID, synthetic=True, verbose=False)
    share, flagged = project_risk.flag("flood_hazard", {"above": 1.0, "min_share": 0.5}, ctx)
    known = ~np.isnan(share.values)
    assert set(np.unique(share.values[known])) <= {0.0, 1.0}       # synthetic layers are made on the grid
    assert np.array_equal(flagged[known], share.values[known] >= 0.5)
    assert np.isnan(flagged[~known]).all()


def test_a_layer_that_is_a_share_already_needs_only_min_share():
    ctx = LoadContext(GRID, synthetic=True, verbose=False)
    share, flagged = project_risk.flag("protected_area_status", {"min_share": 0.2}, ctx)
    known = ~np.isnan(share.values)
    assert np.array_equal(flagged[known], share.values[known] >= 0.2)
    with pytest.raises(ValueError, match="needs above or below"):
        project_risk.flag("accessibility_travel_time", {"min_share": 0.2}, ctx)      # minutes, not a share


def test_only_exclude_rules_exclude_and_unknown_stays_unknown():
    landslide = np.array([1.0, 1.0, 0.0, 0.0, np.nan])
    conflict = np.array([0.0, 1.0, 0.0, np.nan, 0.0])
    flags = {"landslide_hazard": landslide, "conflict_fragility_index": conflict}
    rules = {"landslide_hazard": {"action": "warn"}, "conflict_fragility_index": {"action": "exclude"}}
    assert np.array_equal(project_risk.excluded(flags, rules), [0, 1, 0, np.nan, 0], equal_nan=True)
    rules["conflict_fragility_index"]["action"] = "warn"
    assert np.array_equal(project_risk.excluded(flags, rules), [0, 0, 0, 0, 0])
