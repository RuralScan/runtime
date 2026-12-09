import numpy as np
import pytest

from nbs_runtime.curves import evaluate_nodes

X, S = [600, 700, 1000, 1200], [0.25, 0.5, 0.75, 0.9]


def test_nodes_are_exact():
    assert evaluate_nodes(X, S, X) == pytest.approx(S)


def test_linear_between_nodes():
    assert evaluate_nodes(X, S, [650, 850])[0] == pytest.approx(0.375)
    assert evaluate_nodes(X, S, [650, 850])[1] == pytest.approx(0.625)


def test_outside_is_unknown_by_default():
    out = evaluate_nodes(X, S, [599.9, 1200.1, 4000])
    assert np.isnan(out).all()


def test_clamp_repeats_end_nodes():
    assert evaluate_nodes(X, S, [100, 4000], outside="clamp") == pytest.approx([0.25, 0.9])


def test_missing_input_is_unknown_not_zero():
    out = evaluate_nodes(X, S, [np.nan, 800], outside="clamp")
    assert np.isnan(out[0]) and out[1] > 0


def test_works_on_2d_rasters():
    out = evaluate_nodes(X, S, np.array([[600, 700], [1000, 5000]]))
    assert out.shape == (2, 2) and np.isnan(out[1, 1])


# ---- the evidence rule: hard limits rule out, the end score is held elsewhere ----

def test_evidence_mode_holds_the_end_score_and_zeroes_past_a_hard_limit():
    import math

    from nbs_runtime.curves import beyond_limits, evaluate_nodes

    x, s = [2.5, 10.0, 35.0], [1.0, 0.6, 0.2]
    v = np.array([0.0, 5.0, 36.0, 50.0, np.nan])
    out = evaluate_nodes(x, s, v, "evidence", (-math.inf, 40.0))        # "none" below, hard limit 40 above
    assert out[0] == 1.0                       # below the first node, no limit: end score held
    assert out[2] == 0.2                       # past the last node but inside the limit: held
    assert out[3] == 0.0                       # past the hard limit: unsuitable
    assert np.isnan(out[4])                    # no data stays unknown
    assert list(beyond_limits(v, (None, 40.0))) == [False, False, False, True, False]
    assert np.isnan(evaluate_nodes(x, s, v, "unknown", (None, 40.0))[2])        # the old rule is still there
