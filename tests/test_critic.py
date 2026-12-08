import numpy as np
import pytest

from nbs_runtime.critic import critic
from nbs_runtime.runconfig import RunConfig
from nbs_runtime.sensitivity import leave_one_out
from nbs_runtime.suitability import NO_DATA, NOT_ELIGIBLE, OUTSIDE_AOI, SCORED, compute
from recipe_helpers import toy_family

# ------------------------------------------------------------------ the method


def test_critic_reproduces_the_published_example():
    # Diakoulaki, Mavrotas and Papayannakis 1995, tables 2 and 3 (the same check as RuralScan/runtime PR #11)
    cols = {"profitability": [1, .578, .524, .455, .418, .404, .298, 0],
            "market_share": [.212, 0, .446, .785, .650, 1, .845, .790],
            "productivity": [.996, 1, .460, .200, .401, .069, .335, 0]}
    for scale in ("fixed", "minmax"):                 # these columns already span 0-1, so both agree
        w = critic(cols, scale=scale).weights
        assert w == pytest.approx({"profitability": .202, "market_share": .481, "productivity": .317}, abs=.001)


def test_a_constant_criterion_gets_zero_and_is_reported():
    r = critic({"a": [0, .5, 1, .2], "b": [1, .5, 0, .6], "c": [1, 1, 1, 1]})
    assert r.constant == ("c",) and r.weights["c"] == 0
    assert r.weights["a"] + r.weights["b"] == pytest.approx(1)


def test_no_weights_are_invented():
    r = critic({"a": [0, .5, 1], "b": [0, .5, 1]})               # move together perfectly
    assert r.weights is None and "together" in r.reason
    r = critic({"a": [0, .5, 1], "c": [4, 4, 4]})                 # only one varies
    assert r.weights is None and "fewer than two" in r.reason
    r = critic({"a": [0, 1], "b": [1, 0]})                        # too few cells
    assert r.weights is None and "too few" in r.reason


def test_a_duplicate_is_not_merged():
    a, b = [0, 0, 1, 1], [0, 1, 0, 1]
    assert critic({"a": a, "b": b}).weights == pytest.approx({"a": .5, "b": .5})
    assert critic({"a": a, "a_copy": a, "b": b}).weights == pytest.approx({"a": .25, "a_copy": .25, "b": .5})


def test_mask_and_missing_values_are_left_out():
    a = np.array([0, .5, 1, .2, np.nan, 9.0])
    b = np.array([1, .5, 0, .6, .3, 9.0])
    r = critic({"a": a, "b": b}, mask=np.array([1, 1, 1, 1, 1, 0], dtype=bool))
    assert r.n == 4                                               # NaN row and masked row dropped


def test_rows_give_one_line_per_variable():
    rows = critic({"a": [0, .5, 1, .2], "b": [1, .5, 0, .6], "c": [1, 1, 1, 1]}).rows()
    assert [r["variable"] for r in rows] == ["a", "b", "c"] and rows[2]["weight"] == 0


# ------------------------------------------------------------------ in the index


def _toy(tmp_path):
    root, roles = toy_family(tmp_path)         # rain limiting; slope and ndvi modulating
    from nbs_runtime.recipes import load_family
    return load_family("toy", "fam", root, roles)


def test_compute_with_critic_weights(tmp_path):
    fam = _toy(tmp_path)
    rng = np.random.default_rng(0)
    lay = {"rain": np.full((20, 20), 900.0), "temp": np.full((20, 20), 20.0), "slope": rng.uniform(0, 30, (20, 20)), "ndvi": np.full((20, 20), 0.5)}
    r = compute(fam, lay, weights="critic", outside="clamp")
    assert r.weight_mode == "critic" and r.critic is not None
    assert r.critic.constant == ("ndvi",)                         # one varying score: nothing to compare
    assert r.weights == pytest.approx({"slope": .5, "ndvi": .5}) and any("no weights" in n for n in r.notes)
    lay["ndvi"] = rng.uniform(0.1, 0.9, (20, 20))
    r = compute(fam, lay, weights="critic", outside="clamp")
    assert sum(r.weights.values()) == pytest.approx(1) and min(r.weights.values()) > 0


def test_critic_falls_back_to_equal_when_it_cannot_identify_weights(tmp_path):
    fam = _toy(tmp_path)
    lay = {"rain": np.full((5, 5), 900.0), "temp": np.full((5, 5), 20.0), "slope": np.full((5, 5), 5.0), "ndvi": np.full((5, 5), 0.5)}
    r = compute(fam, lay, weights="critic", outside="clamp")
    assert r.weights == pytest.approx({"slope": .5, "ndvi": .5})
    assert any("CRITIC gave no weights" in n for n in r.notes)


def test_critic_uses_only_cells_that_get_a_score(tmp_path):
    fam = _toy(tmp_path)
    rng = np.random.default_rng(1)
    slope = rng.uniform(0, 30, (10, 10))
    ndvi = rng.uniform(0.1, 0.9, (10, 10))
    G = np.ones((10, 10))
    G[:5] = 0                                                     # half not eligible
    lay = {"rain": np.full((10, 10), 900.0), "temp": np.full((10, 10), 20.0), "slope": slope, "ndvi": ndvi}
    r = compute(fam, lay, G, weights="critic", outside="clamp")
    assert r.critic.n == 50


def test_leave_one_out_keeps_the_critic_weights(tmp_path):
    fam = _toy(tmp_path)
    rng = np.random.default_rng(2)
    lay = {"rain": np.full((10, 10), 900.0), "temp": np.full((10, 10), 20.0),
           "slope": rng.uniform(0, 30, (10, 10)), "ndvi": rng.uniform(0.1, 0.9, (10, 10))}
    base = compute(fam, lay, weights="critic", outside="clamp")
    loo = leave_one_out(fam, lay, base=base, outside="clamp")
    assert set(loo) == {"rain", "temp", "slope", "ndvi"}


def test_unknown_weight_mode_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="weights must be one of"):
        compute(_toy(tmp_path), {"rain": [900.0], "temp": [20.0], "slope": [5.0], "ndvi": [.5]}, weights="entropy")


def test_run_config_accepts_critic():
    cfg = RunConfig.from_dict({"run": {"nbs": "a", "family": "b", "weights": "critic"},
                               "aoi": {"bbox": [-72, 18, -71, 19]}})
    assert cfg.validate() == []


# ------------------------------------------------------------------ outside the study area


def test_cells_outside_the_area_are_their_own_state_and_left_out_of_counts(tmp_path):
    fam = _toy(tmp_path)
    lay = {"rain": np.array([900.0, 900.0, np.nan, 900.0]), "temp": np.full(4, 20.0),
           "slope": np.array([5.0, 5.0, 5.0, 5.0]), "ndvi": np.full(4, .5)}
    inside = np.array([True, True, True, False])
    r = compute(fam, lay, np.array([1.0, 0.0, 1.0, 1.0]), weights="equal", outside="clamp", inside=inside)
    assert list(r.status) == [SCORED, NOT_ELIGIBLE, NO_DATA, OUTSIDE_AOI]
    assert np.isnan(r.S[3])
    counts = r.status_counts()
    assert "outside the study area" not in counts and sum(counts.values()) == 3
    assert r.status_counts(include_outside_aoi=True)["outside the study area"] == 1
