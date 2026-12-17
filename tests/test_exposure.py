"""Hazard x exposure: exposure.py."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_evidence
from nbs_runtime import exposure, project_risk
from nbs_runtime.data.variables_loader import LoadContext
from nbs_runtime.grid import Grid
from nbs_runtime.opportunity import HIGH, LOW, MEDIUM, NONE, NOT_ASSESSED
from nbs_runtime.runconfig import RunConfig
from nbs_runtime.space import IN, OUT_CLASS, OUTSIDE_AOI
from nbs_runtime.workflow import Risk


def test_every_hazard_has_a_project_risk_rule_and_known_exposures():
    rules = project_risk.read_rules()
    for hazard, exposed in exposure.EXPOSED.items():
        assert hazard in rules and set(exposed) <= set(exposure.UNITS)


def test_a_familys_own_t6_row_replaces_the_practices(tmp_path):
    path = tmp_path / "weights.csv"
    path.write_text("nbs_id,family,priority,weight\n"
                    "toy,,flood_hazard,2\ntoy,,drought_hazard,1\ntoy,toy__fam,drought_hazard,0\n", encoding="utf-8")
    assert exposure.reducible("toy", "fam", path) == {"flood_hazard"}
    assert exposure.reducible("toy", "other", path) == {"flood_hazard", "drought_hazard"}


@requires_evidence
def test_mangroves_reduce_coastal_flood_and_cyclone_wind():
    hazards = {p for p in exposure.reducible("mangrove_restoration", "tidal_coastal") if p.endswith("_hazard")}
    assert hazards == {"coastal_flood_hazard", "wind_cyclone_hazard"}


def test_the_amount_exposed_is_the_flagged_share_times_what_is_there():
    # three cells: flood on cells 0 and 1, no data on cell 2; people only on cells 0 and 2
    flags = {"flood_hazard": np.array([[1.0, 1.0, np.nan]]), "drought_hazard": np.array([[0.0, 1.0, 1.0]])}
    data = {"flood_hazard": SimpleNamespace(values=np.array([[0.5, 1.0, 1.0]])),
            "drought_hazard": SimpleNamespace(values=np.array([[0.0, 1.0, 1.0]]))}
    risk = Risk({}, flags, data)
    amounts = {"population": np.array([[100.0, 0.0, 50.0]]), "cropland": np.array([[0.0, 0.0, 2.0]])}
    space = SimpleNamespace(state=np.array([[IN, OUT_CLASS, OUT_CLASS]]), inside=np.array([[True, False, False]]))
    rows, classes, most = exposure.assess(risk, amounts, {"flood_hazard"}, space)
    by = {(r["hazard"], r["exposed"]): r for r in rows}
    assert by["flood_hazard", "population"]["study_area"] == 50 and by["flood_hazard", "population"]["space"] == 50
    assert by["drought_hazard", "cropland"]["study_area"] == 2 and not by["drought_hazard", "cropland"]["can_reduce"]
    # cell 1 is flooded but has nobody on it; cell 2 has cropland in drought, which the practice does not reduce
    assert list(classes[0]) == [exposure.REDUCIBLE, exposure.NO_RISK, exposure.RISK]
    assert list(most["population"][0]) == [50, 0, 0] and list(most["cropland"][0]) == [0, 0, 2]


def test_amounts_load_offline():
    grid = Grid.from_bbox((-72.6, 18.3, -72.0, 18.8), 5000)
    amounts = exposure.load_amounts(LoadContext(grid, synthetic=True, verbose=False))
    assert set(amounts) == set(exposure.UNITS) and all(a.shape == grid.shape for a in amounts.values())


def test_people_exposed_is_log_people_scaled_over_the_space():
    # six cells in the space, one outside it and one outside the study area; flood (which the practice reduces) on all
    flags = {"flood_hazard": np.ones((1, 8)), "fire_hazard": np.ones((1, 8))}
    data = {"flood_hazard": SimpleNamespace(values=np.ones((1, 8))), "fire_hazard": SimpleNamespace(values=np.ones((1, 8)))}
    # log(1 + people) is scaled over the exposed cells of the space, from 20 people (0) to 10,000 (1): the cuts
    # at 1/3 and 2/3 fall near 160 and 1,300 people
    people = np.array([[0.0, 20, 22, 500, 1000, 10000, 1e6, 50]])
    state = np.array([[IN] * 6 + [OUT_CLASS, OUTSIDE_AOI]])
    space = SimpleNamespace(state=state, inside=state == IN)
    variable = exposure.people_exposed(Risk({}, flags, data), {"population": people}, {"flood_hazard"}, space)
    # 20 and 22 people get the same class; a town of a million outside the space does not stretch the scale
    assert list(variable.classes[0]) == [NONE, LOW, LOW, MEDIUM, MEDIUM, HIGH, HIGH, NOT_ASSESSED]
    assert np.isnan(variable.shares[:, 0, 7]).all() and variable.assessed
    # fire is not reduced by the practice, so it alone exposes nobody
    alone = exposure.people_exposed(Risk({}, flags, data), {"population": people}, set(), space)
    assert list(alone.classes[0][:7]) == [NONE] * 7


def test_the_run_file_switches_hazard_x_exposure():
    assert RunConfig.from_dict({"run": {"nbs": "toy", "family": "fam"}}).opportunity.exposure
    off = RunConfig.from_dict({"run": {"nbs": "toy", "family": "fam"}, "opportunity": {"exposure": False}})
    assert off.opportunity.exposure is False


def test_road_density_adds_up_to_the_length_of_the_road(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import LineString

    from nbs_runtime.data.hf import road_density

    grid = Grid.from_bbox((-72.5, 18.5, -72.4, 18.6), 5000)
    lat = 18.55
    road = tmp_path / "roads.shp"
    gpd.GeoDataFrame(geometry=[LineString([(-72.5, lat), (-72.4, lat)])], crs=4326).to_file(road)
    density = road_density(road, grid)
    length_km = 0.1 * 111.32 * np.cos(np.radians(lat))
    assert (density * grid.cell_area_km2()[:, None]).sum() == pytest.approx(length_km, rel=0.01)
    assert (density > 0).sum(axis=1).tolist().count(0) == grid.shape[0] - 1        # one row of cells only
