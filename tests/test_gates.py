"""Threshold gates from gates.json rule land out like hard limits; class and expert gates are listed, not applied."""
import json

import numpy as np

from conftest import requires_evidence
from nbs_runtime.data.variables_loader import LoadContext
from nbs_runtime.grid import Grid
from nbs_runtime.plan import plan
from nbs_runtime.recipes import load_family
from nbs_runtime.runconfig import RunConfig
from nbs_runtime.suitability import HARD_LIMIT, SCORED, compute
from nbs_runtime.workflow import explain_pixel, load_inputs
from recipe_helpers import write_recipe, write_roles

GATES = [
    {"name": "slope", "variable": "slope", "type": "threshold", "unit": "degrees", "max": 45.0},
    {"name": "soil_ph", "variable": "soil_ph", "type": "threshold", "unit": "pH", "min": 3.5, "max": 10.0},
    {"name": "land_cover", "variable": "land_cover", "type": "classes", "yes": ["pasture"], "no": ["urban"]},
    {"type": "expert", "name": "grazing_present", "input": "grazing_system_present", "status": "needs review"},
]


def gated_family(tmp_path):
    """slope has a curve in percent and a gate in degrees; soil_ph has only a gate."""
    root = tmp_path / "recipes"
    write_recipe(root, "toy", "fam", "slope", [0, 200], [1.0, 0.0], unit="percent")
    (root / "toy" / "fam" / "gates.json").write_text(json.dumps({"gates": GATES}), encoding="utf-8")
    roles = write_roles(tmp_path / "roles.toml", {"slope": "modulating"})
    return load_family("toy", "fam", root, roles)


def test_threshold_gates_are_read_and_the_others_listed(tmp_path):
    fam = gated_family(tmp_path)
    assert [g.label for g in fam.gates] == ["slope <= 45 degrees", "soil_ph 3.5 to 10 pH"]
    assert fam.gate_variables == ("soil_ph",)
    assert fam.layer_unit("slope") == "percent" and fam.layer_unit("soil_ph") == "pH"
    assert len(fam.gates_not_applied) == 2 and "land_cover classes" in fam.gates_not_applied[0]
    assert set(fam.manifest()["gates"]) == {"slope <= 45 degrees", "soil_ph 3.5 to 10 pH"}


def test_a_gate_rules_land_out_in_its_own_unit(tmp_path):
    fam = gated_family(tmp_path)
    slope = np.array([[10.0, 110.0, 10.0, 10.0]])        # percent: 110% is about 48 degrees
    ph = np.array([[6.0, 6.0, 3.0, np.nan]])              # pH 3 fails; unknown pH rules nothing out
    r = compute(fam, {"slope": slope, "soil_ph": ph}, weights="equal", outside="evidence")
    assert r.status.tolist() == [[SCORED, HARD_LIMIT, HARD_LIMIT, SCORED]]
    assert r.S[0, 1] == 0 and r.S[0, 2] == 0
    assert r.gate_counts() == {"slope <= 45 degrees": 1, "soil_ph 3.5 to 10 pH": 1}
    assert r.hard_limit_counts() == {"slope": 0}         # curve hard limits stay separate from gates
    assert "gate soil_ph 3.5 to 10 pH: fails" in explain_pixel(r, fam, {"slope": slope, "soil_ph": ph}, 0, 2)


def test_gates_follow_the_hard_limit_switch_and_need_their_layer(tmp_path):
    fam = gated_family(tmp_path)
    layers = {"slope": np.array([110.0]), "soil_ph": np.array([3.0])}
    assert compute(fam, layers, weights="equal", outside="unknown").status.tolist() == [SCORED]
    r = compute(fam, {"slope": np.array([10.0])}, weights="equal", outside="evidence")
    assert r.status.tolist() == [SCORED]
    assert any("gates not applied (no layer in their unit): soil_ph" in n for n in r.notes)


@requires_evidence
def test_load_inputs_brings_the_gate_data_it_can_and_plan_lists_the_rest():
    fam = load_family("agroforestry", "silvopastoral")
    grid = Grid.from_bbox((-72.5, 18.4, -72.3, 18.6), 5000)
    inputs = load_inputs(fam, LoadContext(grid, synthetic=True, verbose=False), "skip")
    assert {"annual_precipitation", "slope", "soil_ph", "mean_annual_temperature"} <= set(inputs.layers)
    assert "soil_depth_to_bedrock" not in inputs.layers and not inputs.errors
    cfg = RunConfig.load("config/runs/agroforestry_cross_family.toml",
                         {"run": {"family": "silvopastoral"}})
    warnings = plan(cfg).warnings
    assert "gate soil_depth_to_bedrock >= 10 cm: NOT applied, no data (no table in config/variables.toml)" in warnings
    assert any(w.startswith("gate land_cover classes") for w in warnings)
