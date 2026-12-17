"""Eligible land cover from the papers' terms: the evidence's land_cover.json, mapped in config/land_cover_terms.toml."""
import json
import tomllib

from conftest import requires_evidence
from nbs_runtime import land_cover
from nbs_runtime.land_cover import TERMS_PATH, from_evidence
from nbs_runtime.plan import plan
from nbs_runtime.rasters import WORLDCOVER_CODES
from nbs_runtime.recipes import discover, load_family
from nbs_runtime.runconfig import RunConfig
from recipe_helpers import toy_family


def write_terms(root, included, excluded):
    path = root / "toy" / "fam" / "land_cover.json"
    path.write_text(json.dumps({"practice": "toy", "family": "fam", "variable": "land_cover", "shape": "terms",
                                "included": included, "excluded": excluded, "source": "test"}), encoding="utf-8")


def test_excluded_terms_win_and_unusable_terms_are_named(tmp_path):
    root, _ = toy_family(tmp_path)
    write_terms(root, ["cropland", "pasture", "forest", "irrigated", "moon rock"], ["tree crops", "urban"])
    found = from_evidence("toy", "fam", root)
    assert found.classes == (30, 40)              # forest's tree cover is excluded by tree crops
    assert found.no_class == ("irrigated",)
    assert found.unknown == ("moon rock",)


def test_no_terms_file_means_no_evidence(tmp_path):
    root, _ = toy_family(tmp_path)
    assert from_evidence("toy", "fam", root) is None


def test_a_terms_file_is_not_a_curve(tmp_path):
    root, roles = toy_family(tmp_path)
    write_terms(root, ["cropland"], [])
    assert "land_cover.json" not in [p.name for p in discover(root)[("toy", "fam")]]
    assert "land_cover" not in [r.variable for r in load_family("toy", "fam", root, roles).recipes]


def test_every_mapped_class_is_a_worldcover_class():
    table = tomllib.loads(TERMS_PATH.read_text(encoding="utf-8"))["terms"]
    assert {c for classes in table.values() for c in classes} <= set(WORLDCOVER_CODES)


def test_classes_come_from_the_evidence_unless_the_run_file_sets_them(tmp_path, monkeypatch):
    root, _ = toy_family(tmp_path)
    write_terms(root, ["cropland", "scrub"], [])
    monkeypatch.setattr(land_cover, "from_evidence", lambda nbs, family: from_evidence(nbs, family, root))
    run = {"run": {"nbs": "toy", "family": "fam"}}
    from_terms = RunConfig.from_dict(run).eligibility
    assert (from_terms.classes, from_terms.classes_from) == ((20, 40), "evidence")
    by_hand = RunConfig.from_dict({**run, "eligibility": {"classes": [30]}}).eligibility
    assert (by_hand.classes, by_hand.classes_from) == ((30,), "run file")
    elsewhere = RunConfig.from_dict({"run": {"nbs": "toy", "family": "other"}}).eligibility
    assert (elsewhere.classes, elsewhere.classes_from) == ((20, 30, 40), "default")


@requires_evidence
def test_the_plan_says_where_the_land_cover_classes_come_from():
    cfg = RunConfig.from_dict({"run": {"nbs": "agroforestry", "family": "planted_silvoarable"}})
    assert cfg.eligibility.classes == (30, 40)
    p = plan(cfg)
    assert any("from the papers' land-cover terms" in w for w in p.warnings)
