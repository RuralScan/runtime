"""The opportunity space: one state per cell from suitability, its classes and the project-risk flags."""
import json
from pathlib import Path

import numpy as np
import pytest

from nbs_runtime import project_risk, space
from nbs_runtime.data.variables_loader import LoadContext
from nbs_runtime.grid import Grid
from nbs_runtime.plan import plan
from nbs_runtime.runconfig import RunConfig
from nbs_runtime.space import (
    IN,
    OUT_CLASS,
    OUT_RISK,
    OUT_SUITABILITY,
    OUTSIDE_AOI,
    STATE,
    UNKNOWN_RISK,
    UNKNOWN_SUITABILITY,
)
from nbs_runtime.suitability import (
    HARD_LIMIT,
    NO_DATA,
    NOT_ELIGIBLE,
    OUTSIDE_EVIDENCE,
    SCORED,
    Classes,
    classify,
)
from nbs_runtime.suitability import OUTSIDE_AOI as NOT_IN_AREA
from nbs_runtime.workflow import add_to_run, load_risk, risk_rules

CFG = Path(__file__).resolve().parents[1] / "config" / "runs" / "agroforestry_cross_family.toml"
GRID = Grid.from_bbox((-72.5, 18.5, -72.4, 18.6), 5000)          # 3 rows by 3 columns
NAN = np.nan
EXCLUDE = {"min_share": 0.5, "action": "exclude"}
WARN = {"min_share": 0.5, "action": "warn"}


def suitability(status, classes, k=4):
    """The suitability states and classes of a few cells, written by hand."""
    return np.array(status, dtype=np.uint8), Classes(np.array(classes, dtype=np.int8), np.linspace(0, 1, k + 1), k, {})


def all_scored(n, cls=4):
    return suitability([SCORED] * n, [cls] * n)


# ------------------------------------------------------------------ states

def test_every_cell_gets_the_first_state_that_applies():
    status, cls = suitability(
        [NOT_IN_AREA, NOT_ELIGIBLE, HARD_LIMIT, NO_DATA, OUTSIDE_EVIDENCE, SCORED, SCORED, SCORED, SCORED, SCORED],
        [-1, -1, 0, -1, -1, 0, 2, 4, 3, 4])
    flood = np.array([1, 1, 1, 1, 1, 1, 1, 1, NAN, 0.0])          # an excluding rule
    s = space.build(status, cls, keep=(3, 4), flags={"flood": flood}, rules={"flood": EXCLUDE})
    assert list(s.state) == [OUTSIDE_AOI, OUT_SUITABILITY, OUT_SUITABILITY, UNKNOWN_SUITABILITY,
                             UNKNOWN_SUITABILITY, OUT_SUITABILITY, OUT_CLASS, OUT_RISK, UNKNOWN_RISK, IN]
    # risk decides only on cells in a kept class: a flag does not turn "unknown" or "low class" into "excluded"
    assert list(s.candidate) == [False] * 7 + [True] * 3
    assert sum(s.counts().values()) == 9 and s.counts()[STATE[IN]] == 1


def test_without_rules_the_space_is_the_kept_classes():
    status, cls = suitability([SCORED] * 4, [1, 2, 3, 4])
    assert list(space.build(status, cls, keep=(3, 4)).state) == [OUT_CLASS, OUT_CLASS, IN, IN]
    assert list(space.build(status, cls, keep=(1, 4)).state) == [IN, OUT_CLASS, OUT_CLASS, IN]


def test_a_warning_keeps_the_cell_and_is_counted():
    status, cls = all_scored(4)
    flags = {"heat": np.array([1, 1, 0, NAN]), "fire": np.array([1, 0, 0, NAN])}
    s = space.build(status, cls, keep=(4,), flags=flags, rules={"heat": WARN, "fire": WARN})
    assert (s.state == IN).all()
    assert list(s.warnings) == [2, 1, 0, 0] and list(s.warnings_unknown) == [0, 0, 0, 2]


def test_an_excluding_rule_without_data_leaves_the_cell_unknown_unless_another_rule_takes_it_out():
    status, cls = all_scored(3)
    flags = {"flood": np.array([NAN, NAN, 0.0]), "park": np.array([0.0, 1.0, 0.0])}
    s = space.build(status, cls, keep=(4,), flags=flags, rules={"flood": EXCLUDE, "park": EXCLUDE})
    assert list(s.state) == [UNKNOWN_RISK, OUT_RISK, IN]


def test_an_ignored_rule_does_nothing():
    status, cls = all_scored(2)
    s = space.build(status, cls, keep=(4,), flags={"flood": np.array([1.0, NAN])},
                    rules={"flood": {"min_share": 0.5, "action": "ignore"}})
    assert (s.state == IN).all() and not s.rules and not s.warnings.any()


def test_a_rule_whose_layer_did_not_load_is_unknown_everywhere():
    status, cls = all_scored(2)
    s = space.build(status, cls, keep=(4,), flags={}, rules={"flood": EXCLUDE, "heat": WARN})
    assert (s.state == UNKNOWN_RISK).all() and list(s.warnings_unknown) == [1, 1]
    assert sum("did not load" in n for n in s.notes) == 2
    s = space.build(status, cls, keep=(4,), flags={}, rules={"heat": WARN})
    assert (s.state == IN).all()                                   # a warning without data is not a reason to doubt


def test_the_exclusions_are_those_of_project_risk():
    rng = np.random.default_rng(1)
    rules = {"a": EXCLUDE, "b": EXCLUDE, "c": WARN}
    flags = {v: rng.choice([0.0, 1.0, NAN], size=(6, 7)) for v in rules}
    status, cls = suitability(np.full((6, 7), SCORED), np.full((6, 7), 4))
    s = space.build(status, cls, keep=(4,), flags=flags, rules=rules)
    out = project_risk.excluded(flags, rules)
    assert np.array_equal(s.state == OUT_RISK, out == 1)
    assert np.array_equal(s.state == UNKNOWN_RISK, np.isnan(out))
    assert np.array_equal(s.state == IN, out == 0)


def test_a_flag_on_another_grid_is_an_error():
    status, cls = all_scored(3)
    with pytest.raises(ValueError, match="grid"):
        space.build(status, cls, keep=(4,), flags={"flood": np.zeros(4)}, rules={"flood": EXCLUDE})


# ------------------------------------------------------------------ classes

def test_classes_are_kept_from_the_top_when_fewer_can_be_told_apart():
    assert space.kept_classes((3, 4), 4, 4) == (3, 4)
    assert space.kept_classes((3, 4), 4, 3) == (2, 3)             # the two highest of three
    assert space.kept_classes((3, 4), 4, 1) == (1,)
    assert space.kept_classes((1,), 4, 1) == ()                   # the lowest of four has no match in one class


def test_tied_scores_fall_back_to_fewer_classes_and_the_note_says_so():
    S = np.array([0.2] * 5 + [0.5] * 5 + [0.9] * 5 + [NAN])       # three distinct scores: four classes do not fit
    cls = classify(S, k=4)
    assert cls.k == 3
    status = np.where(np.isnan(S), NO_DATA, SCORED).astype(np.uint8)
    s = space.build(status, cls, keep=(3, 4), n_classes=4)
    assert s.keep == (2, 3) and "kept from the top: moderate, high" in s.notes[0]
    assert (s.state[:5] == OUT_CLASS).all() and (s.state[5:15] == IN).all() and s.state[15] == UNKNOWN_SUITABILITY


def test_class_names_follow_the_number_of_classes():
    assert [space.class_name(c, 4) for c in (1, 2, 3, 4)] == ["low", "moderate", "high", "very high"]
    assert space.class_name(2, 7) == "class 2"


# ------------------------------------------------------------------ areas

@pytest.fixture
def small():
    """3 x 3 cells: the top row out, the middle row in, the bottom row in but for one excluded cell."""
    status, cls = suitability(np.full(GRID.shape, SCORED), [[1, 1, 1], [3, 4, 4], [4, 4, 4]])
    park = np.zeros(GRID.shape)
    park[2, 0] = 1
    heat = np.array([[0, 0, 0], [1, 1, 0], [1, NAN, 0.0]])
    flags, rules = {"park": park, "heat": heat}, {"park": EXCLUDE, "heat": WARN}
    return space.build(status, cls, keep=(3, 4), flags=flags, rules=rules), flags


def test_areas_add_up_and_count_the_eligible_part_of_each_cell(small):
    s, _ = small
    km2 = space.cell_area(GRID)
    assert km2.shape == GRID.shape and km2[0, 0] < 25 and km2[0, 0] < km2[2, 0]      # narrower further north
    share = np.full(GRID.shape, 0.6)
    a = space.areas(s, GRID, share)
    assert a["study_area_km2"] == pytest.approx(km2.sum())
    assert sum(v["km2"] for v in a["states"].values()) == pytest.approx(a["study_area_km2"])
    assert sum(v["share"] for v in a["states"].values()) == pytest.approx(1)
    assert a["space"]["cells"] == 5 and a["space"]["km2"] == pytest.approx(km2[1].sum() + km2[2, 1:].sum())
    assert a["space"]["eligible_km2"] == pytest.approx(0.6 * a["space"]["km2"])
    assert a["candidate_km2"] == pytest.approx(km2[1:].sum())
    by_class = a["space"]["by_class"]
    assert list(by_class) == ["very high", "high"] and by_class["high"]["cells"] == 1
    assert sum(v["km2"] for v in by_class.values()) == pytest.approx(a["space"]["km2"])
    assert a["space"]["by_warnings"]["1"] == pytest.approx(km2[1, :2].sum())          # the excluded cell is not counted
    assert sum(a["space"]["by_warnings"].values()) == pytest.approx(a["space"]["km2"])
    assert space.areas(s, GRID)["space"]["eligible_km2"] == pytest.approx(a["space"]["km2"])   # no shares: whole cells


def test_areas_can_be_limited_to_some_cells(small):
    s, _ = small
    west = np.zeros(GRID.shape, dtype=bool)
    west[:, 0] = True
    a = space.areas(s, GRID, where=west)
    assert a["space"]["cells"] == 1 and a["states"][STATE[OUT_RISK]]["cells"] == 1
    assert a["study_area_km2"] == pytest.approx(space.cell_area(GRID)[:, 0].sum())


def test_rule_effects_show_what_each_rule_flags_among_the_candidates(small):
    s, flags = small
    km2 = space.cell_area(GRID)
    park, heat = space.rule_effects(s, flags, GRID)
    assert (park["variable"], park["action"]) == ("park", "exclude")
    assert park["candidate_flagged_km2"] == pytest.approx(km2[2, 0]) and park["candidate_unknown_km2"] == 0
    assert park["flagged_share_of_study_area"] == pytest.approx(1 / 9)
    assert heat["candidate_flagged_km2"] == pytest.approx(km2[1, :2].sum() + km2[2, 0])
    assert heat["candidate_unknown_km2"] == pytest.approx(km2[2, 1])
    assert heat["flagged_share_of_study_area"] == pytest.approx(3 / 8)                # of the cells with data
    not_loaded = space.build(*suitability(np.full(GRID.shape, SCORED), np.full(GRID.shape, 4)), keep=(4,),
                             rules={"wind": WARN})
    wind, = space.rule_effects(not_loaded, {}, GRID)
    assert wind["loaded"] is False and wind["candidate_flagged_km2"] is None
    assert wind["candidate_unknown_km2"] == pytest.approx(km2.sum())


def test_the_space_by_admin_unit(small):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("rasterio")
    from shapely import box

    s, _ = small
    left, right, bottom, top = GRID.extent
    middle = left + GRID.resolution_deg
    units = gpd.GeoDataFrame({"name": ["West", "East"]}, crs=4326,
                             geometry=[box(left, bottom, middle, top), box(middle, bottom, right, top)])
    rows = space.by_unit(s, GRID, units, list(units["name"]))
    assert [r["unit"] for r in rows] == ["East", "West"]                              # largest space first
    total = space.areas(s, GRID)
    assert sum(r["space_km2"] for r in rows) == pytest.approx(total["space"]["km2"])
    assert sum(r["study_area_km2"] for r in rows) == pytest.approx(total["study_area_km2"])
    assert rows[1]["excluded_by_risk_km2"] == pytest.approx(space.cell_area(GRID)[2, 0])


# ------------------------------------------------------------------ the run: config, rules, flags, outputs

def test_the_run_file_sets_the_classes_kept_and_the_actions():
    cfg = RunConfig.load(CFG)
    assert (cfg.space.n_classes, cfg.space.keep, cfg.space.edges) == (4, (3, 4), ())
    assert cfg.project_risk.actions == {} and not cfg.validate()
    over = RunConfig.load(CFG, {"space": {"keep": [4]}, "project_risk": {"actions": {"flood_hazard": "exclude"}}})
    assert over.space.keep == (4,) and over.project_risk.actions == {"flood_hazard": "exclude"}
    assert over.fingerprint() != cfg.fingerprint()                 # a different space is a different run
    assert json.loads(over.to_json())["space"] == {"n_classes": 4, "keep": [4], "edges": []}


def test_invalid_space_and_actions_are_reported():
    def problems(**sections):
        return RunConfig.from_dict({"aoi": {"bbox": [-72, 18, -71, 19]}, **sections}).validate()

    assert len(problems(space={"keep": [0, 5]})) == 1
    assert len(problems(space={"keep": []})) == 1
    assert len(problems(space={"keep": [4, 4]})) == 1
    assert len(problems(space={"edges": [0.0, 0.5, 0.4, 0.8, 1.0]})) == 1              # not increasing
    assert len(problems(space={"edges": [0.0, 0.5, 1.0]})) == 1                       # 4 classes need 5 limits
    assert not problems(space={"n_classes": 2, "keep": [2], "edges": [0.0, 0.5, 1.0]})
    assert len(problems(project_risk={"actions": {"flood_hazard": "drop"}})) == 1
    with pytest.raises(ValueError):
        RunConfig.from_dict({"space": {"kept": [4]}})


def test_the_run_replaces_the_action_of_a_rule_and_nothing_else():
    base = project_risk.read_rules()
    rules = risk_rules({"flood_hazard": "exclude", "volcano_hazard": "ignore"})
    assert rules["flood_hazard"] == {**base["flood_hazard"], "action": "exclude"}
    assert rules["volcano_hazard"]["action"] == "ignore" and rules["fire_hazard"] == base["fire_hazard"]
    assert risk_rules() == base
    with pytest.raises(ValueError, match="no rule"):
        risk_rules({"floods": "exclude"})
    with pytest.raises(ValueError, match="action"):
        risk_rules({"flood_hazard": "drop"})


def test_a_misspelt_rule_in_the_run_is_a_hold():
    p = plan(RunConfig.load(CFG, {"project_risk": {"actions": {"floods": "exclude"}}}))
    assert any(h.startswith("project risk: floods") for h in p.holds)


def test_the_plan_says_what_excludes_and_that_the_classes_are_relative():
    warnings = " | ".join(plan(RunConfig.load(CFG, {"project_risk": {"actions": {"flood_hazard": "exclude"}}})).warnings)
    assert "flagged for flood_hazard leave the opportunity space" in warnings
    assert "classes kept (high, very high) are the best land here" in warnings
    assert "no rule excludes" in " | ".join(plan(RunConfig.load(CFG)).warnings)


def test_flags_load_for_every_rule_that_is_not_ignored():
    grid = Grid.from_bbox((-72.6, 18.3, -72.0, 18.8), 2000)
    inside = np.ones(grid.shape, dtype=bool)
    inside[:, :5] = False
    rules = risk_rules({"volcano_hazard": "ignore", "electrification_index": "warn"})   # night lights: off by default
    risk = load_risk(rules, LoadContext(grid, synthetic=True, verbose=False), inside)
    assert "electrification_index" in risk.flags and set(risk.flags) == set(rules) - {"volcano_hazard"} == set(risk.rules) and not risk.errors
    for flagged in risk.flags.values():
        assert flagged.shape == grid.shape and np.isnan(flagged[:, :5]).all()         # blank outside the study area
        assert set(np.unique(flagged[~np.isnan(flagged)])) <= {0.0, 1.0}


def test_a_later_step_is_added_to_a_saved_run(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"synthetic": True, "files": ["arrays.npz", "manifest.json"]}))
    state = np.zeros(GRID.shape)
    files = add_to_run(tmp_path, GRID, "space", {"keep": [3, 4], "km2": np.float64(12.5)}, {"state": state},
                       {"space": [state]}, {"by_unit": [{"unit": "West", "km2": 7.5}], "empty": []})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["synthetic"] is True and manifest["space"] == {"keep": [3, 4], "km2": 12.5}
    assert {"arrays.npz", "manifest.json", "space.npz", "by_unit.csv"} <= set(manifest["files"])
    assert {f.name for f in files} >= {"space.npz", "by_unit.csv", "manifest.json"}
    assert (tmp_path / "by_unit.csv").read_text().splitlines() == ["unit,km2", "West,7.5"]
    assert not (tmp_path / "empty.csv").exists()                   # a table without rows writes nothing
    with np.load(tmp_path / "space.npz") as z:
        assert z["state"].shape == GRID.shape


def test_the_space_figure_is_written(small, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from nbs_runtime import viz

    s, _ = small
    viz.plot_space(s, GRID, True, tmp_path / "space.png")
    assert (tmp_path / "space.png").stat().st_size > 5000


def test_t3_reads_a_flag_for_the_practice_and_a_family_row_wins(tmp_path):
    table = tmp_path / "threats.csv"
    table.write_text("nbs_id,family,hazard,sensitivity,confidence,evidence_ids,reason\n"
                     "agroforestry,,flood_hazard,moderate,low,ev_1,shared\n"
                     "agroforestry,agroforestry__silvopastoral,flood_hazard,high,medium,ev_2,own\n"
                     "wetland_management,,flood_hazard,low,high,ev_3,other practice\n", encoding="utf-8")
    assert project_risk.threats("agroforestry", "cross_family", table)["flood_hazard"]["sensitivity"] == "moderate"
    assert project_risk.threats("agroforestry", "silvopastoral", table)["flood_hazard"]["sensitivity"] == "high"
    assert project_risk.threats("riparian_buffer", "planted", table) == {}


def test_the_plan_says_how_much_each_flag_threatens_the_practice():
    warnings = " | ".join(plan(RunConfig.load(CFG)).warnings)
    assert "project risk: the threat of drought_hazard to agroforestry is moderate" in warnings


def test_future_climate_sources_hargreaves_and_flag():
    from nbs_runtime import future
    from nbs_runtime.data.variables_loader import extraterrestrial_radiation, hargreaves

    s = future.specs("MPI-ESM1-2-HR", "ssp370", "2041-2070")
    assert s["annual_precipitation"].path.endswith(
        "2041-2070/MPI-ESM1-2-HR/ssp370/bio/CHELSA_bio12_2041-2070_mpi-esm1-2-hr_ssp370_V.2.1.tif")
    assert s["temperature_only_thermal_day_count"].path.endswith(
        "ssp370/tas/CHELSA_mpi-esm1-2-hr_r1i1p1f1_w5e5_ssp370_tas_{month}_2041_2070_norm.tif")
    assert s["aridity_index"].derive == "aridity_change" and s["aridity_index"].params["past"][1].endswith(
        "1981-2010/tasmax/CHELSA_tasmax_{month}_1981-2010_V.2.1.tif")
    # FAO-56 example 8: 20 degrees south on 3 September, Ra = 32.2 MJ m-2 day-1
    assert float(extraterrestrial_radiation(np.array([-20.0]), 246)[0]) == pytest.approx(32.2, abs=0.1)
    hot, mild = (np.full((12, 1, 1), t) for t in (32.0, 26.0))
    pet = hargreaves(hot, mild, np.array([18.5]))
    assert 1200 < float(pet[0, 0]) < 2000                    # mm a year, a tropical lowland
    assert float(hargreaves(hot, hot - 12, np.array([18.5]))[0, 0]) > float(pet[0, 0])  # a wider range dries more
    in_space = np.array([True, True, False])
    flagged = future.flag(in_space, np.array([4, 2, 4]), (3, 4))
    assert flagged[:2].tolist() == [0.0, 1.0] and np.isnan(flagged[2])


def test_t3_warnings_put_serious_threats_first_and_skip_none(monkeypatch):
    from nbs_runtime import plan as plan_module

    rows = {"drought_hazard": {"sensitivity": "low", "confidence": "medium"},
            "flood_hazard": {"sensitivity": "none", "confidence": "high"},
            "fire_hazard": {"sensitivity": "high", "confidence": "low", "exposure": "fire on young stands"}}
    monkeypatch.setattr(plan_module, "threats", lambda nbs, family: rows)
    warnings = [w for w in plan(RunConfig.load(CFG)).warnings if "the threat of" in w]
    assert warnings[0].startswith("project risk (serious): the threat of fire_hazard to agroforestry is high "
                                  "for fire on young stands (low confidence")
    assert "drought_hazard" in warnings[-1] and not warnings[-1].startswith("project risk (serious)")
    assert not any("flood_hazard" in w for w in warnings)
