"""CRITIC weights: let the data say how much each criterion distinguishes places.

CRITIC (CRiteria Importance Through Intercriteria Correlation; Diakoulaki, Mavrotas and Papayannakis 1995,
https://doi.org/10.1016/0305-0548(94)00059-H, equations 2-6) gives a criterion more weight when

    1. it varies a lot across the places compared (standard deviation sd_j), and
    2. it disagrees with the other criteria (low correlation r_jk), so it brings information they do not.

    C_j = sd_j * sum over k != j of (1 - r_jk)          w_j = C_j / sum(C)

Here the criteria are the 0-1 scores (z) of the modulating variables in the cells that get a suitability
score. The scores already share a scale and a direction (1 = best), so by default they are used as they are
(scale="fixed"); scale="minmax" stretches each to 0-1 first, as in the original paper.

What CRITIC is not (RuralScan/method, methodology-reference/reviews/critic-assessment-2026-11-24.md):
- It measures variation and conflict in this sample of cells, not how important a variable is. The weights
  change with the area, the eligible cells, the hard limits and the grid.
- A variable that barely varies (soil carbon whose score is 1 almost everywhere) gets almost no weight, even
  if it matters agronomically: it simply cannot tell cells apart here.
- Two near-copies of the same information are not merged: together they can get more weight than either.
- Fewer than two varying criteria, or criteria that move together perfectly, give no weights at all; nothing
  is invented in that case (``weights`` is None and ``reason`` says why).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

SCALES = ("fixed", "minmax")


@dataclass(frozen=True)
class Critic:
    weights: dict[str, float] | None          # sum to 1; None when they cannot be identified
    sd: dict[str, float]                       # standard deviation of each criterion (after scaling)
    correlation: dict[str, dict[str, float]]   # Pearson correlation between the varying criteria
    information: dict[str, float]              # C_j = sd_j * sum_k (1 - r_jk); 0 for a constant criterion
    constant: tuple[str, ...]                  # criteria with no variation (left out, weight 0)
    n: int                                     # cells (or alternatives) used
    scale: str
    reason: str | None = None                  # why there are no weights, if there are none

    def rows(self) -> list[dict[str, Any]]:
        """One row per criterion, for a table."""
        names = list(self.sd) + [c for c in self.constant if c not in self.sd]
        conflict = {j: sum(1 - r for k, r in self.correlation.get(j, {}).items() if k != j) for j in names}
        return [{"variable": j, "sd": self.sd.get(j, 0.0), "conflict": conflict.get(j, 0.0),
                 "information": self.information.get(j, 0.0),
                 "weight": None if self.weights is None else self.weights.get(j, 0.0)} for j in names]

    def manifest(self) -> dict[str, Any]:
        return {"weights": self.weights, "sd": self.sd, "information": self.information,
                "correlation": self.correlation, "constant": list(self.constant), "n": self.n,
                "scale": self.scale, "reason": self.reason}


def critic(columns: Mapping[str, Any], scale: str = "fixed", mask: Any = None,
           sample_size: int | None = 200_000, seed: int = 0) -> Critic:
    """CRITIC weights of the criteria in `columns` (name -> array of values, all the same shape).

    mask         True for the cells to use (for example, the cells that get a score); None = all
    sample_size  above this many complete cells a random sample is used (correlations converge quickly);
                 None uses every cell
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    if not columns:
        raise ValueError("no criteria")
    names = list(columns)
    X = np.stack([np.asarray(columns[k], dtype=float).ravel() for k in names])
    keep = np.all(np.isfinite(X), axis=0)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool).ravel()
    X = X[:, keep]
    if sample_size is not None and X.shape[1] > sample_size:
        idx = np.random.default_rng(seed).choice(X.shape[1], size=sample_size, replace=False)
        X = X[:, np.sort(idx)]
    n = X.shape[1]
    if n < 3:
        return Critic(None, {}, {}, {k: 0.0 for k in names}, (), n, scale,
                      f"only {n} complete cell(s): too few to measure variation and correlation")

    lo, hi = X.min(axis=1), X.max(axis=1)
    constant = tuple(k for k, a, b in zip(names, lo, hi) if b - a <= 1e-12)
    varying = [i for i, k in enumerate(names) if k not in constant]
    V = X[varying]
    if scale == "minmax" and varying:
        V = (V - lo[varying, None]) / (hi[varying] - lo[varying])[:, None]
    sd = {names[i]: float(s) for i, s in zip(varying, V.std(axis=1))}       # population sd (n cancels)
    R = np.corrcoef(V) if len(varying) > 1 else np.ones((1, 1))
    R = np.atleast_2d(R)
    correlation = {names[i]: {names[j]: float(R[a, b]) for b, j in enumerate(varying)}
                   for a, i in enumerate(varying)}
    information = {k: 0.0 for k in names}
    for a, i in enumerate(varying):
        information[names[i]] = sd[names[i]] * float(sum(1 - R[a, b] for b in range(len(varying)) if b != a))
    total = sum(information.values())
    if len(varying) < 2:
        reason = "fewer than two criteria vary: CRITIC cannot compare them"
        return Critic(None, sd, correlation, information, constant, n, scale, reason)
    if total <= 1e-12:
        reason = "the varying criteria move together perfectly: no criterion adds information"
        return Critic(None, sd, correlation, information, constant, n, scale, reason)
    weights = {k: information[k] / total for k in names}
    return Critic(weights, sd, correlation, information, constant, n, scale)
