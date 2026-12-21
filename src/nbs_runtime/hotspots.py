"""Priority and hotspots: the classes of the opportunity variables, weighted by the user.

    priority of a cell = sum(weight x class score) / sum(weights)       none 0, low 0.33, medium 0.66, high 1

It is computed only inside the opportunity space, with the weights the user gives. A cell where a variable
that has a weight is not assessed has no priority: it is unknown, never 0. A hotspot is a cell whose
priority reaches the threshold the user chooses. Nothing is rescaled afterwards.

`evaluate` does the sum with the method's evaluator (priority.py), which also records what went in. `score`
does the same sum with numpy, fast enough to redraw a map while a slider moves. A test keeps them equal.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import priority
from .grid import Grid
from .opportunity import NOT_ASSESSED, Classified
from .project_risk import practice_rows
from .recipes import EVIDENCE_DIR
from .space import IN, UNKNOWN_RISK, UNKNOWN_SUITABILITY, Space, cell_area

EFFECTS = EVIDENCE_DIR / "runtime_inputs" / "t6" / "weights.csv"


@dataclass
class Priority:
    H: np.ndarray                    # 0 to 1 where it is known; NaN outside the space and where it is unknown
    weights: dict[str, float]        # the weights used, adding up to 1; variables with weight 0 are left out
    unknown: np.ndarray              # True in the space where a variable with a weight is not assessed


def class_scores() -> np.ndarray:
    """The score of each class in the method contract: none, low, medium, high."""
    policy, _ = priority.contract()
    return np.array([policy["class_scores"][name] for name in policy["class_order"]])


def coverage(classified: Mapping[str, Classified], space: Space) -> dict[str, float]:
    """The part of the opportunity space where each variable is assessed, from 0 to 1."""
    inside = space.inside
    return {v: float((c.classes[inside] != NOT_ASSESSED).mean()) if c.assessed and inside.any() else 0.0
            for v, c in classified.items()}


def evidence_weights(nbs: str, family: str, path: Path | str = EFFECTS) -> dict[str, float]:
    """T6: priority -> the practice's weight from the evidence, 0 to 3. Harms and ungraded benefits are 0."""
    return {v: float(row["weight"]) for v, row in practice_rows(path, "priority", nbs, family).items()}


def default_weights(classified: Mapping[str, Classified], space: Space, evidence: Mapping[str, float] | None = None,
                    min_coverage: float = 0.5) -> dict[str, float]:
    """Where to start when the user gives no weights: the `evidence` weights (T6), or without them 1, for every
    variable assessed on most of the space.

    A variable assessed on a small part of the space (flooding: only where the land floods) would leave the
    rest without a priority, so it starts at 0 and the user adds it on purpose. If no variable covers most
    of the space, every variable with data counts. If the evidence weights none of them, they count the same.
    """
    wide = {v: 1.0 for v, share in coverage(classified, space).items() if share >= min_coverage}
    wide = wide or {v: 1.0 for v, c in classified.items() if c.assessed}
    if evidence:
        return {v: evidence[v] for v in wide if evidence.get(v, 0) > 0} or wide
    return wide


def weights_for(classified: Mapping[str, Classified], weights: Mapping[str, float] | None = None,
                space: Space | None = None) -> dict[str, float]:
    """The weights of a run, adding up to 1. Without any, they are `default_weights`.

    A weight on a variable that is not assessed is an error: it would leave every cell unknown.
    """
    if not weights:
        weights = (default_weights(classified, space) if space is not None
                   else {v: 1.0 for v, c in classified.items() if c.assessed})
    unknown = sorted(set(weights) - set(classified))
    if unknown:
        raise ValueError(f"no opportunity variable called {', '.join(unknown)}; they are {', '.join(classified)}")
    if any(w < 0 for w in weights.values()):
        raise ValueError("a weight cannot be negative")
    no_data = [v for v, w in weights.items() if w > 0 and not classified[v].assessed]
    if no_data:
        raise ValueError(f"{', '.join(no_data)}: not assessed in this run, so it cannot take a weight; give it 0")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("every weight is 0: give at least one variable a weight")
    return {v: w / total for v, w in weights.items() if w > 0}


def score(classified: Mapping[str, Classified], space: Space, weights: Mapping[str, float] | None = None) -> Priority:
    """The priority of every cell of the space, with numpy."""
    used = weights_for(classified, weights, space)
    scores = class_scores()
    H = np.zeros(space.state.shape)
    unknown = np.zeros(space.state.shape, dtype=bool)
    for variable, weight in used.items():
        classes = classified[variable].classes
        unknown |= classes == NOT_ASSESSED
        H += weight * scores[np.clip(classes, 0, len(scores) - 1)]
    unknown &= space.inside
    H[~space.inside | unknown] = np.nan
    return Priority(H, used, unknown)


def evaluate(classified: Mapping[str, Classified], space: Space, weights: Mapping[str, float] | None = None,
             context: str = "opportunity space") -> tuple[Priority, dict[str, Any]]:
    """The same priority from the method's evaluator, and its record of what went in.

    Each variable goes in as its class number (0 none to 3 high), with a rule that leaves the number as it
    is: the classes were set in config/opportunity.toml, the evaluator weights them.
    """
    used = weights_for(classified, weights, space)
    policy, _ = priority.contract()
    in_space = {IN: True, UNKNOWN_SUITABILITY: None, UNKNOWN_RISK: None}
    config = {
        "format": policy["format"], "purpose": "analysis", "context": context,
        "variables": [{"table": "T5", "variable_id": v, "unit": "class", "mcda_role": "priority", "concern_id": v,
                       "classification_id": f"{v}-class"} for v in used],
        "rules": [{"classification_id": f"{v}-class", "version": "1", "method": "thresholds",
                   "direction": "higher_is_more_concern", "unit": "class", "missing": "unknown", "cuts": [0, 1, 2],
                   "context": "class numbers set by config/opportunity.toml: 0 none, 1 low, 2 medium, 3 high",
                   "decision_ref": classified[v].rule.decision} for v in used],
        "selection": {v: {"variable": f"T5:{v}", "reason": "the measure connected for this concern"} for v in used},
        "weights": dict(used),
    }
    layers = {f"T5:{v}": {"unit": "class", "source_ref": classified[v].dataset or v,
                          "values": [None if c == NOT_ASSESSED else float(c) for c in classified[v].classes.ravel()]}
              for v in used}
    result = priority.run(config, layers, [in_space.get(int(s), False) for s in space.state.ravel()])
    H = np.array([np.nan if p["score"] is None else p["score"] for p in result["pixels"]]).reshape(space.state.shape)
    unknown = space.inside & np.isnan(H)
    record = {k: result[k] for k in ("format", "purpose", "context", "contract_pin", "configuration_sha256",
                                     "opportunity_sha256", "inputs", "weights", "counts")}
    return Priority(H, used, unknown), record


def hotspots(p: Priority, threshold: float) -> np.ndarray:
    """True where the priority reaches the threshold. Unknown cells are never hotspots."""
    with np.errstate(invalid="ignore"):
        return p.H >= threshold - 1e-12


def summary(p: Priority, threshold: float, space: Space, grid: Grid, share: np.ndarray | None = None,
            where: np.ndarray | None = None) -> dict[str, Any]:
    """Areas in km2: the space, the part with a priority, the part unknown and the hotspots.

    `share` (the eligible part of each cell) gives the eligible area of the hotspots; `where` limits every
    number to some cells.
    """
    km2 = cell_area(grid)
    here = np.ones(space.state.shape, dtype=bool) if where is None else where
    inside, hot = space.inside & here, hotspots(p, threshold) & here
    eligible = km2 if share is None else km2 * np.nan_to_num(share)
    known = inside & ~np.isnan(p.H)
    area = float(km2[inside].sum())
    return {"threshold": threshold, "space_km2": area, "with_priority_km2": float(km2[known].sum()),
            "unknown_km2": float(km2[p.unknown & here].sum()), "hotspot_km2": float(km2[hot].sum()),
            "hotspot_eligible_km2": float(eligible[hot].sum()),
            "hotspot_share_of_space": float(km2[hot].sum()) / area if area else None,
            "mean_priority": float(np.average(p.H[known], weights=km2[known])) if known.any() else None}


def by_unit(p: Priority, threshold: float, space: Space, grid: Grid, units, names: Sequence[str],
            share: np.ndarray | None = None) -> list[dict[str, Any]]:
    """The hotspots in each admin unit of a GeoDataFrame, largest eligible hotspot area first."""
    rows = [{"unit": name, **summary(p, threshold, space, grid, share, where=grid.mask(units.iloc[[i]]))}
            for i, name in enumerate(names)]
    for row in rows:
        del row["threshold"]
    return sorted(rows, key=lambda r: r["hotspot_eligible_km2"], reverse=True)
