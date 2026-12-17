"""A hard limit with no optimum is a flat curve: it rules land out and enters neither L nor M."""
import numpy as np

from conftest import requires_evidence
from nbs_runtime.recipes import LIMIT_ONLY, load_family
from nbs_runtime.suitability import HARD_LIMIT, SCORED, compute
from recipe_helpers import write_recipe, write_roles


def test_a_flat_curve_rules_land_out_without_changing_the_score(tmp_path):
    root = tmp_path / "recipes"
    write_recipe(root, "toy", "fam", "slope", [0, 200], [1.0, 0.0])
    write_recipe(root, "toy", "fam", "soil_ph", [3.5, 10.0], [1.0, 1.0], valid_range=[3.5, 10.0])
    write_recipe(root, "toy", "fam", "soil_depth", [15.0], [1.0], valid_range=[15.0, "none"])   # one limit, one node
    roles = {"slope": "modulating", "soil_ph": "modulating", "soil_depth": "limiting"}
    fam = load_family("toy", "fam", root, write_roles(tmp_path / "roles.toml", roles))
    assert fam.roles == {**roles, "soil_ph": LIMIT_ONLY, "soil_depth": LIMIT_ONLY}

    layers = {"slope": np.full(3, 50.0), "soil_ph": np.array([6.0, 3.0, 6.0]), "soil_depth": np.array([50.0, 50.0, 5.0])}
    r = compute(fam, layers, weights="equal", outside="evidence")
    assert r.status.tolist() == [SCORED, HARD_LIMIT, HARD_LIMIT]
    assert r.S[0] == 0.75                                 # slope alone: the flat curves change nothing


@requires_evidence
def test_the_silvopastoral_hard_limits_are_limit_only():
    fam = load_family("agroforestry", "silvopastoral")
    flat = {v for v, role in fam.roles.items() if role == LIMIT_ONLY}
    assert flat == {"annual_precipitation", "mean_annual_temperature", "slope", "soil_ph"}
    assert "soil_depth_to_bedrock" in fam.skipped                 # no data, so no role
