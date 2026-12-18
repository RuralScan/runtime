"""Priority and hotspots: the classes of the opportunity variables, weighted by the user."""
from pathlib import Path

import numpy as np
import pytest

from nbs_runtime import hotspots, space
from nbs_runtime import opportunity as opp
from nbs_runtime.grid import Grid
from nbs_runtime.opportunity import HIGH, LOW, MEDIUM, NONE, NOT_ASSESSED, Classified
from nbs_runtime.runconfig import RunConfig
from nbs_runtime.suitability import NO_DATA, NOT_ELIGIBLE, SCORED, Classes

CFG = Path(__file__).resolve().parents[1] / "config" / "runs" / "agroforestry_cross_family.toml"
GRID = Grid.from_bbox((-72.5, 18.5, -72.4, 18.6), 5000)          # 3 rows by 3 columns
RULES = opp.read_rules()


def variable(name, classes):
    """An opportunity variable with the given class of each cell; None = no data connected."""
    if classes is None:
        return Classified(RULES[name], np.full(GRID.shape, NOT_ASSESSED, dtype=np.int8), reason="no data")
    classes = np.array(classes, dtype=np.int8).reshape(GRID.shape)
    return Classified(RULES[name], classes, shares=np.zeros((4, *GRID.shape)), dataset=f"test {name}")


def the_space(status=None):
    status = np.full(GRID.shape, SCORED) if status is None else np.array(status).reshape(GRID.shape)
    return space.build(status, Classes(np.full(GRID.shape, 4), np.linspace(0, 1, 5), 4, {}), keep=(4,))


@pytest.fixture
def classified():
    return {
        "flood_hazard": variable("flood_hazard", [HIGH, HIGH, LOW, LOW, NOT_ASSESSED, MEDIUM, NONE, HIGH, HIGH]),
        "heat_stress_hazard": variable("heat_stress_hazard", [HIGH, NONE, LOW, MEDIUM, HIGH, MEDIUM, NONE, LOW, HIGH]),
        "drought_hazard": variable("drought_hazard", None),
    }


def test_priority_is_the_weighted_average_of_the_class_scores(classified):
    assert list(hotspots.class_scores()) == [0.0, 0.33, 0.66, 1.0]
    p = hotspots.score(classified, the_space())                    # no weights: the two with data count the same
    assert p.weights == {"flood_hazard": 0.5, "heat_stress_hazard": 0.5}
    assert p.H.ravel()[:4] == pytest.approx([1.0, 0.5, 0.33, 0.495])
    p = hotspots.score(classified, the_space(), {"flood_hazard": 3, "heat_stress_hazard": 1})
    assert p.weights == {"flood_hazard": 0.75, "heat_stress_hazard": 0.25}
    assert p.H.ravel()[1] == pytest.approx(0.75) and p.H.ravel()[3] == pytest.approx(0.75 * 0.33 + 0.25 * 0.66)


def test_without_weights_a_variable_assessed_on_little_of_the_space_starts_at_zero(classified):
    sparse = dict(classified, flood_hazard=variable("flood_hazard", [HIGH] + [NOT_ASSESSED] * 8))     # as real floods are
    s = the_space()
    assert hotspots.coverage(sparse, s) == pytest.approx({"flood_hazard": 1 / 9, "heat_stress_hazard": 1, "drought_hazard": 0})
    assert hotspots.default_weights(sparse, s) == {"heat_stress_hazard": 1.0}
    p = hotspots.score(sparse, s)
    assert p.weights == {"heat_stress_hazard": 1.0} and not p.unknown.any()            # the space keeps a priority
    asked = hotspots.score(sparse, s, {"flood_hazard": 1, "heat_stress_hazard": 1})    # the user can still add it
    assert asked.unknown.sum() == 8
    only_sparse = {"flood_hazard": sparse["flood_hazard"]}
    assert hotspots.default_weights(only_sparse, s) == {"flood_hazard": 1.0}            # nothing else: use what there is


def test_a_cell_is_unknown_when_a_weighted_variable_is_not_assessed_there(classified):
    p = hotspots.score(classified, the_space())
    assert np.isnan(p.H.ravel()[4]) and p.unknown.ravel()[4] and p.unknown.sum() == 1      # never scored as 0
    heat_only = hotspots.score(classified, the_space(), {"flood_hazard": 0, "heat_stress_hazard": 1})
    assert heat_only.H.ravel()[4] == 1.0 and not heat_only.unknown.any()                   # weight 0: not needed


def test_priority_exists_only_inside_the_space(classified):
    s = the_space([SCORED, NOT_ELIGIBLE, NO_DATA] + [SCORED] * 6)
    p = hotspots.score(classified, s)
    assert np.isnan(p.H.ravel()[1:3]).all() and not p.unknown.ravel()[1:3].any() and p.H.ravel()[0] == 1.0


@pytest.mark.parametrize("weights, why", [
    ({"drought_hazard": 1}, "not assessed in this run"),
    ({"floods": 1}, "no opportunity variable called floods"),
    ({"flood_hazard": -1, "heat_stress_hazard": 1}, "cannot be negative"),
    ({"flood_hazard": 0}, "every weight is 0"),
])
def test_weights_that_cannot_be_used_are_an_error(classified, weights, why):
    with pytest.raises(ValueError, match=why):
        hotspots.score(classified, the_space(), weights)


def test_the_method_evaluator_gives_the_same_priority(classified):
    rng = np.random.default_rng(4)
    grid = Grid.from_bbox((-72.6, 18.3, -72.0, 18.8), 2000)
    rules = opp.read_rules()
    many = {v: Classified(rules[v], rng.choice([-1, 0, 1, 2, 3], size=grid.shape, p=[.1, .2, .3, .2, .2]).astype(np.int8),
                          shares=np.zeros((4, *grid.shape)), dataset=v)
            for v in ("flood_hazard", "heat_stress_hazard", "water_stress")}
    status = rng.choice([SCORED, NOT_ELIGIBLE, NO_DATA], size=grid.shape, p=[.6, .3, .1])
    s = space.build(status, Classes(rng.integers(1, 5, size=grid.shape), np.linspace(0, 1, 5), 4, {}), keep=(3, 4))
    weights = {"flood_hazard": 2, "heat_stress_hazard": 1, "water_stress": 0.5}
    fast = hotspots.score(many, s, weights)
    slow, record = hotspots.evaluate(many, s, weights, "test")
    assert np.allclose(fast.H, slow.H, equal_nan=True) and np.array_equal(fast.unknown, slow.unknown)
    assert record["weights"] == pytest.approx(fast.weights) and record["purpose"] == "analysis"
    assert record["counts"]["scored"] == int((~np.isnan(fast.H)).sum())
    assert record["contract_pin"]["repository"] == "RuralScan/method" and set(record["inputs"]) == set(weights)


def test_hotspots_reach_the_threshold_and_unknown_cells_never_do(classified):
    p = hotspots.score(classified, the_space())
    assert list(hotspots.hotspots(p, 0.66).ravel()) == [True, False, False, False, False, True, False, True, True]
    assert hotspots.hotspots(p, 1.0).sum() == 2 and not hotspots.hotspots(p, 0.01).ravel()[4]


def test_the_summary_adds_up(classified):
    p, s = hotspots.score(classified, the_space()), the_space()
    km2 = space.cell_area(GRID)
    got = hotspots.summary(p, 0.66, s, GRID, share=np.full(GRID.shape, 0.5))
    assert got["space_km2"] == pytest.approx(km2.sum())
    assert got["with_priority_km2"] + got["unknown_km2"] == pytest.approx(got["space_km2"])
    assert got["hotspot_km2"] == pytest.approx(km2.ravel()[[0, 5, 7, 8]].sum())
    assert got["hotspot_eligible_km2"] == pytest.approx(0.5 * got["hotspot_km2"])
    assert got["hotspot_share_of_space"] == pytest.approx(got["hotspot_km2"] / got["space_km2"])
    assert 0 < got["mean_priority"] < 1
    west = np.zeros(GRID.shape, dtype=bool)
    west[:, 0] = True
    assert hotspots.summary(p, 0.66, s, GRID, where=west)["hotspot_km2"] == pytest.approx(km2[0, 0])


def test_hotspots_by_admin_unit(classified):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    from shapely import box

    p, s = hotspots.score(classified, the_space()), the_space()
    left, right, bottom, top = GRID.extent
    middle = left + GRID.resolution_deg
    units = gpd.GeoDataFrame({"name": ["West", "East"]}, crs=4326,
                             geometry=[box(left, bottom, middle, top), box(middle, bottom, right, top)])
    rows = hotspots.by_unit(p, 0.66, s, GRID, units, list(units["name"]))
    assert [r["unit"] for r in rows] == ["East", "West"] and "threshold" not in rows[0]
    assert sum(r["hotspot_km2"] for r in rows) == pytest.approx(hotspots.summary(p, 0.66, s, GRID)["hotspot_km2"])


def test_a_weight_on_a_variable_without_data_holds_the_run():
    from nbs_runtime.plan import plan

    held = plan(RunConfig.load(CFG, {"priority": {"weights": {"drought_hazard": 1, "floods": 2, "heat_stress_hazard": 1}}}))
    assert any("no opportunity variable called floods" in h for h in held.holds)
    assert any("drought_hazard cannot take a weight" in h for h in held.holds)
    fine = plan(RunConfig.load(CFG, {"priority": {"weights": {"heat_stress_hazard": 1, "drought_hazard": 0}}}))
    assert not [h for h in fine.holds if h.startswith("priority")]
    assert any(w.startswith("priority: no weights given") for w in plan(RunConfig.load(CFG)).warnings)


def test_the_run_file_holds_the_weights_and_the_threshold():
    cfg = RunConfig.load(CFG)
    assert cfg.priority.weights == {} and cfg.priority.threshold == 0.66 and not cfg.validate()
    over = RunConfig.load(CFG, {"priority": {"weights": {"flood_hazard": 2}, "threshold": 0.5}})
    assert over.priority.weights == {"flood_hazard": 2} and over.fingerprint() != cfg.fingerprint()
    for bad in ({"threshold": 0}, {"threshold": 1.2}, {"weights": {"flood_hazard": -1}}, {"start": "rank"}):
        assert len(RunConfig.load(CFG, {"priority": bad}).validate()) == 1


def test_without_weights_the_evidence_gives_them(classified, tmp_path):
    table = tmp_path / "weights.csv"
    table.write_text("nbs_id,family,priority,effect,confidence,weight,evidence_ids,reason\n"
                     "agroforestry,,flood_hazard,strong_positive,high,3,ev_1,a\n"
                     "agroforestry,,heat_stress_hazard,slight_positive,low,0,ev_2,b\n", encoding="utf-8")
    evidence = hotspots.evidence_weights("agroforestry", "cross_family", table)
    assert evidence == {"flood_hazard": 3.0, "heat_stress_hazard": 0.0}
    s = the_space()
    assert hotspots.default_weights(classified, s, evidence) == {"flood_hazard": 3.0}     # ungraded: no weight
    assert hotspots.default_weights(classified, s, {"heat_stress_hazard": 0.0}) == {    # nothing weighted: equal
        "flood_hazard": 1.0, "heat_stress_hazard": 1.0}


def test_the_plan_names_the_priorities_the_evidence_gives_no_weight():
    from nbs_runtime.plan import plan

    warning = next(w for w in plan(RunConfig.load(CFG)).warnings if w.startswith("priority: no weights given"))
    assert "start from the evidence (T6, 0 to 3)" in warning
    equal = RunConfig.load(CFG, {"priority": {"start": "equal"}})
    assert any("counts the same" in w for w in plan(equal).warnings)


def test_the_plan_warns_of_each_harm_the_evidence_finds(monkeypatch):
    from nbs_runtime import plan as plan_module

    rows = {"water_stress": {"effect": "slight_negative", "confidence": "medium", "weight": "0"},
            "rural_poverty": {"effect": "moderate_positive", "confidence": "high", "weight": "2"}}
    monkeypatch.setattr(plan_module, "practice_rows", lambda *args: rows)
    warnings = plan_module.plan(RunConfig.load(CFG)).warnings
    assert ("trade-off: agroforestry makes water_stress worse (slight negative, medium confidence; "
            "why: evidence/runtime_inputs/t6/weights.csv)") in warnings
    assert not any("makes rural_poverty worse" in w for w in warnings)
