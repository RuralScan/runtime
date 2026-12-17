import json
import math

import pytest

from conftest import requires_evidence
from nbs_runtime.recipes import (
    RecipeError,
    discover,
    load_family,
    load_recipe,
    load_roles,
    validate_all,
)
from recipe_helpers import toy_family, write_recipe, write_roles

# ------------------------------------------------------------------ the curves of the evidence repository


@requires_evidence
def test_evidence_curves_are_readable():
    assert validate_all() == []


@requires_evidence
def test_agroforestry_cross_family_from_the_evidence():
    fam = load_family("agroforestry", "cross_family")
    # Pete's review of evidence #176: the regional rainfall, elevation and slope tables do not score family-wide
    assert set(fam.variables) == {"ndvi", "soil_ph", "soil_organic_carbon", "soil_drainage"}
    assert [r.variable for r in fam.limiting] == ["soil_drainage"]
    assert "aridity_index" not in fam.variables                                 # aridity withheld whole (#166)
    w = fam.modulating_weights("equal")
    assert set(w) == {"ndvi", "soil_ph", "soil_organic_carbon"} and sum(w.values()) == pytest.approx(1)
    if fam.unweighted:                                   # the pinned evidence gives no weight for slope and ndvi
        with pytest.raises(RecipeError, match="without weight"):
            fam.modulating_weights("recipe")
    m = fam.manifest()
    assert len(m["curves"]["soil_ph"]["sha256"]) == 64 and m["evidence"]["pinned_commit"]


def test_a_variable_with_two_curves_takes_the_one_in_the_data_unit(tmp_path):
    root = tmp_path / "recipes"
    write_recipe(root, "toy", "fam", "slope", [0, 30], [1.0, 0.0], unit="percent")
    second = write_recipe(tmp_path / "other", "toy", "fam", "slope", [0, 20], [1.0, 0.0], unit="degrees")
    second.rename(root / "toy" / "fam" / "slope__degrees.json")
    roles = write_roles(tmp_path / "roles.toml", {"slope": "modulating"})
    fam = load_family("toy", "fam", root, roles, data_units={"slope": "degrees"})
    assert fam.recipe("slope").path.name == "slope__degrees.json"
    assert any("slope__degrees.json" in n for n in fam.notes)
    assert load_family("toy", "fam", root, roles).recipe("slope").path.name == "slope.json"


# ------------------------------------------------------------------ one recipe

def test_toy_family_loads(tmp_path):
    root, roles = toy_family(tmp_path)
    fam = load_family("toy", "fam", root, roles)
    assert fam.modulating_weights() == pytest.approx({"slope": 0.6, "ndvi": 0.4})
    assert fam.modulating_weights("equal") == pytest.approx({"slope": 0.5, "ndvi": 0.5})
    assert discover(root) == {("toy", "fam"): sorted((root / "toy" / "fam").glob("*.json"))}


@pytest.mark.parametrize("x, score, msg", [
    ([1, 1, 2], [0.1, 0.2, 0.3], "strictly increasing"),
    ([3, 2, 1], [0.1, 0.2, 0.3], "strictly increasing"),
    ([1, 2, 3], [0.1, 0.2], "nodes"),
    ([1, 2], [0.1, 1.2], "between 0 and 1"),
    ([], [], "at least one node"),
])
def test_bad_functions(tmp_path, x, score, msg):
    p = write_recipe(tmp_path, "nbs", "fam", "v", x, score, weight=1)
    with pytest.raises(RecipeError, match=msg):
        load_recipe(p)


def test_weight_as_list_is_rejected(tmp_path):
    p = write_recipe(tmp_path, "nbs", "fam", "v", [1, 2], [0.1, 0.2], weight=[0.4])
    with pytest.raises(RecipeError, match="not a list"):
        load_recipe(p)


def test_band_must_contain_score(tmp_path):
    p = write_recipe(tmp_path, "nbs", "fam", "v", [1, 2], [0.5, 0.6], low=[0.6, 0.5], high=[0.7, 0.7])
    with pytest.raises(RecipeError, match="low"):
        load_recipe(p)


def test_folder_must_match(tmp_path):
    p = write_recipe(tmp_path, "nbs", "fam", "v", [1, 2], [0.1, 0.2])
    data = json.loads(p.read_text())
    data["family"] = "other"
    p.write_text(json.dumps(data))
    with pytest.raises(RecipeError, match="folder"):
        load_recipe(p)


# ------------------------------------------------------------------ roles and families

def test_roles_default_and_override(tmp_path):
    path = write_roles(tmp_path / "roles.toml", {"a": "limiting", "b": "modulating"},
                       {"mangrove": {"a": "modulating"}})
    assert load_roles("agro", path) == {"a": "limiting", "b": "modulating"}
    assert load_roles("mangrove", path)["a"] == "modulating"


def test_unknown_role_is_rejected(tmp_path):
    path = write_roles(tmp_path / "roles.toml", {"a": "filter"})
    with pytest.raises(RecipeError, match="unknown role"):
        load_roles("x", path)


def test_a_variable_without_role_is_left_out(tmp_path):
    root, roles = toy_family(tmp_path)
    write_recipe(root, "toy", "fam", "extra", [0, 1], [0, 1], weight=0.1)
    fam = load_family("toy", "fam", root, roles)
    assert "extra" not in fam.variables and "no role" in fam.skipped["extra"]


def test_no_curve_with_a_role_is_an_error(tmp_path):
    root = tmp_path / "recipes"
    write_recipe(root, "toy", "fam", "extra", [0, 1], [0, 1])
    with pytest.raises(RecipeError, match="no curve has a role"):
        load_family("toy", "fam", root, write_roles(tmp_path / "roles.toml", {"rain": "limiting"}))


def test_modulating_without_weight_blocks_only_recipe_weights(tmp_path):
    root, roles = toy_family(tmp_path)
    write_recipe(root, "toy", "fam", "ndvi", [0.0, 1.0], [0.0, 1.0])          # no weight
    fam = load_family("toy", "fam", root, roles)
    assert fam.unweighted == ("ndvi",)
    with pytest.raises(RecipeError, match="without weight"):
        fam.modulating_weights("recipe")
    assert fam.modulating_weights("equal") == pytest.approx({"slope": 0.5, "ndvi": 0.5})
    assert fam.manifest()["modulating_weights"] is None


# ------------------------------------------------------------------ the evidence file format

def test_gates_json_is_not_a_curve(tmp_path):
    root, roles = toy_family(tmp_path)
    (root / "toy" / "fam" / "gates.json").write_text('{"gates": []}', encoding="utf-8")
    assert "gates.json" not in [p.name for p in discover(root)[("toy", "fam")]]
    load_family("toy", "fam", root, roles)


def test_valid_range_none_null_and_numbers(tmp_path):
    p = write_recipe(tmp_path, "nbs", "fam", "v", [1, 2], [0.1, 0.2], valid_range=["none", 35.0], limiting=True)
    r = load_recipe(p)
    assert r.valid_range == (-math.inf, 35.0) and r.limits == (None, 35.0) and r.hard_limit is True
    p = write_recipe(tmp_path, "nbs", "fam", "v", [1, 2], [0.1, 0.2], valid_range=[100, None])
    assert load_recipe(p).valid_range == (100.0, None)
    p = write_recipe(tmp_path, "nbs", "fam", "v", [1, 2], [0.1, 0.2], valid_range=["no", None])
    with pytest.raises(RecipeError, match="valid_range"):
        load_recipe(p)


def test_a_suffix_after_two_underscores_names_a_second_curve(tmp_path):
    p = write_recipe(tmp_path, "nbs", "fam", "slope", [1, 2], [0.1, 0.2], unit="degrees")
    p.rename(p.with_name("slope__degrees.json"))
    assert load_recipe(p.with_name("slope__degrees.json")).variable == "slope"


def test_limiting_needs_no_weight(tmp_path):
    root, roles = toy_family(tmp_path)
    write_recipe(root, "toy", "fam", "rain", [500, 2000], [0.2, 1.0])         # no weight
    load_family("toy", "fam", root, roles)
