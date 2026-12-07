"""Turn raw values into 0-1 scores with a curve's linear function.

Between the first and the last node the score is interpolated linearly. What happens outside the nodes is
set by `outside`:

    "evidence"  the rule of the evidence repository (t4/README.md): beyond a number in `valid_range` (a hard
                limit) the land is unsuitable, score 0; anywhere else beyond the nodes the end score is held.
    "unknown"   no evidence beyond the nodes: the score is unknown (NaN) and the pixel "not evaluated".
    "clamp"     the end score is held everywhere, hard limits included. For comparison; label it when used.

A missing input (NaN) is always unknown, never zero.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .recipes import Recipe

OUTSIDE = ("evidence", "unknown", "clamp")


def beyond_limits(values, valid_range: Sequence[float | None]) -> np.ndarray:
    """True where a value is past a hard limit (a finite bound of `valid_range`)."""
    v = np.asarray(values, dtype=float)
    lo, hi = valid_range
    out = np.zeros(v.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        if lo is not None and math.isfinite(lo):
            out |= v < lo
        if hi is not None and math.isfinite(hi):
            out |= v > hi
    return out


def evaluate_nodes(x: Sequence[float], score: Sequence[float], values, outside: str = "unknown",
                   valid_range: Sequence[float | None] = (None, None)) -> np.ndarray:
    if outside not in OUTSIDE:
        raise ValueError(f"outside must be one of {OUTSIDE}")
    xs = np.asarray(x, dtype=float)
    ss = np.asarray(score, dtype=float)
    v = np.asarray(values, dtype=float)
    out = np.interp(v, xs, ss)                       # holds the end score beyond the nodes
    out = np.where(np.isnan(v), np.nan, out)
    if outside == "unknown":
        out = np.where((v < xs[0]) | (v > xs[-1]), np.nan, out)
    elif outside == "evidence":
        out = np.where(beyond_limits(v, valid_range), 0.0, out)
    return out


def evaluate(recipe: Recipe, values, outside: str = "unknown") -> np.ndarray:
    return evaluate_nodes(recipe.x, recipe.score, values, outside, recipe.valid_range)
