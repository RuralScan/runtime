"""A family the evidence leaves unscored on purpose (unassessed.md, no curves) is held with its reason, and is not
mistaken for a missing one."""
import pytest

from nbs_runtime.plan import plan
from nbs_runtime.recipes import RecipeError, load_family
from nbs_runtime.runconfig import RunConfig
from recipe_helpers import toy_family


def test_an_unassessed_family_is_held_and_a_missing_one_still_says_no_curves(tmp_path):
    root, roles = toy_family(tmp_path)
    (root / "toy" / "unscored").mkdir()
    (root / "toy" / "unscored" / "unassessed.md").write_text("why, and local guidance", encoding="utf-8")
    p = plan(RunConfig.from_dict({"run": {"nbs": "toy", "family": "unscored"}}), root, roles)
    assert p.family is None and any("toy/unscored is unassessed by the evidence" in h for h in p.holds)
    with pytest.raises(RecipeError, match="no curves"):
        load_family("toy", "absent", root, roles)
