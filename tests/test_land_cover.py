"""Eligible land cover from the evidence: land_cover.json, a curve over the WorldCover classes."""
import json

import pytest

from conftest import requires_evidence
from nbs_runtime import eligibility
from nbs_runtime.curves import evaluate
from nbs_runtime.eligibility import from_evidence
from nbs_runtime.plan import plan
from nbs_runtime.recipes import RecipeError, load_family, load_recipe
from nbs_runtime.runconfig import RunConfig
from recipe_helpers import toy_family

CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]


def write_land_cover(root, scores, x=CODES):
    path = root / "toy" / "fam" / "land_cover.json"
    path.write_text(json.dumps({"practice": "toy", "family": "fam", "variable": "land_cover",
                                "unit": "ESA WorldCover class", "shape": "classes", "x": x, "score": scores,
                                "source": "test"}), encoding="utf-8")
    return path


def test_the_eligible_classes_are_those_scoring_above_zero(tmp_path):
    root, _ = toy_family(tmp_path)
    path = write_land_cover(root, [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert from_evidence("toy", "fam", root) == ((20, 40), path)


def test_no_land_cover_curve_means_no_evidence(tmp_path):
    root, _ = toy_family(tmp_path)
    assert from_evidence("toy", "fam", root) is None


def test_a_classes_curve_needs_class_codes(tmp_path):
    root, _ = toy_family(tmp_path)
    path = write_land_cover(root, [1, 0], x=[10.5, 20])
    with pytest.raises(RecipeError, match="class codes"):
        load_recipe(path)


def test_land_cover_is_not_part_of_l_or_m(tmp_path):
    root, roles = toy_family(tmp_path)
    write_land_cover(root, [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    fam = load_family("toy", "fam", root, roles)
    assert "land_cover" not in [r.variable for r in fam.recipes]
    assert "land_cover" not in fam.skipped


def test_classes_come_from_the_evidence_unless_the_run_file_sets_them(tmp_path, monkeypatch):
    root, _ = toy_family(tmp_path)
    write_land_cover(root, [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    monkeypatch.setattr(eligibility, "from_evidence", lambda nbs, family: from_evidence(nbs, family, root))
    run = {"run": {"nbs": "toy", "family": "fam"}}
    from_curve = RunConfig.from_dict(run).eligibility
    assert (from_curve.classes, from_curve.classes_from) == ((20, 40), "evidence")
    by_hand = RunConfig.from_dict({**run, "eligibility": {"classes": [30]}}).eligibility
    assert (by_hand.classes, by_hand.classes_from) == ((30,), "run file")
    elsewhere = RunConfig.from_dict({"run": {"nbs": "toy", "family": "other"}}).eligibility
    assert (elsewhere.classes, elsewhere.classes_from) == ((20, 30, 40), "default")


@requires_evidence
def test_the_plan_says_where_the_land_cover_classes_come_from():
    cfg = RunConfig.from_dict({"run": {"nbs": "agroforestry", "family": "planted_silvoarable"}})
    assert cfg.eligibility.classes == (30, 40)
    p = plan(cfg)
    assert any("from the evidence's land_cover.json" in w for w in p.warnings)


@requires_evidence
def test_drainage_is_a_limiting_class_curve():
    fam = load_family("agroforestry", "cross_family")
    drainage = next(r for r in fam.recipes if r.variable == "soil_drainage")
    assert fam.roles["soil_drainage"] == "limiting"
    assert list(evaluate(drainage, [1, 3, 4, 5, 7])) == [1.0, 1.0, 1.0, 0.0, 0.0]
