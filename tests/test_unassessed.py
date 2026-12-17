"""A family the evidence leaves unscored on purpose (unassessed.md, no curves) stays visible, and is not mistaken for
a missing file."""
import pytest

from nbs_runtime.plan import plan
from nbs_runtime.recipes import (
    RecipeError,
    Unassessed,
    discover,
    load_family,
    unassessed,
    validate_all,
)
from nbs_runtime.runconfig import RunConfig
from recipe_helpers import toy_family

REASON = "# toy / unscored: unassessed\n\nAll of this family's evidence is excluded. Local guidance: check the stream.\n"


def with_unassessed_family(tmp_path):
    root, roles = toy_family(tmp_path)
    folder = root / "toy" / "unscored"
    folder.mkdir(parents=True)
    (folder / "unassessed.md").write_text(REASON, encoding="utf-8")
    return root, roles


def test_discovery_lists_it_as_unassessed_with_its_reason(tmp_path):
    root, roles = with_unassessed_family(tmp_path)
    assert list(discover(root)) == [("toy", "fam")]                     # it has nothing to score
    assert unassessed(root) == {("toy", "unscored"): REASON}
    assert validate_all(root, roles) == []                              # and it is not a problem


def test_selecting_it_says_unassessed_and_gives_the_reason(tmp_path):
    root, roles = with_unassessed_family(tmp_path)
    with pytest.raises(Unassessed, match="unassessed by the evidence: no score, ranking or eligibility map") as err:
        load_family("toy", "unscored", root, roles)
    assert err.value.reason == REASON and isinstance(err.value, RecipeError)


def test_a_missing_family_is_not_unassessed(tmp_path):
    root, roles = with_unassessed_family(tmp_path)
    (root / "toy" / "empty").mkdir()
    for family in ("absent", "empty"):
        with pytest.raises(RecipeError, match="no curves") as err:
            load_family("toy", family, root, roles)
        assert not isinstance(err.value, Unassessed)


def test_the_plan_holds_it_as_unassessed(tmp_path):
    root, roles = with_unassessed_family(tmp_path)
    p = plan(RunConfig.from_dict({"run": {"nbs": "toy", "family": "unscored"}}), root, roles)
    assert p.family is None
    assert any("toy/unscored is unassessed by the evidence" in h and "unassessed.md" in h for h in p.holds)
