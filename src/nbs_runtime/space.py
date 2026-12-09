"""The opportunity space: the cells where the practice can be considered, once suitability and project
risk have both been looked at.

    1. Suitability scores every cell and splits the positive scores into classes (suitability.classify).
    2. The run says which classes form the space ([space] keep in the run file).
    3. Project risk raises one flag per factor (project_risk.py). A rule whose action is "exclude" takes a
       flagged cell out; "warn" keeps the cell and counts the flag.

Every cell ends in one state. The first that applies wins:

    OUTSIDE_AOI          outside the study area
    OUT_SUITABILITY      the land cover is not eligible, a hard limit rules the land out, or the score is 0
    UNKNOWN_SUITABILITY  suitability could not be evaluated (no data, or a value outside the evidence)
    OUT_CLASS            scored, but in a class that was not kept
    OUT_RISK             in a kept class, and an "exclude" rule flags it
    UNKNOWN_RISK         in a kept class and not flagged, but an "exclude" rule has no data there
    IN                   in the opportunity space

Unknown is never counted as out or as in: those cells are reported on their own. Risk is a filter on the
suitability classes. It is never added to the score.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .grid import Grid
from .suitability import (
    HARD_LIMIT,
    NO_DATA,
    NOT_ELIGIBLE,
    OUTSIDE_EVIDENCE,
    SCORED,
    Classes,
)

IN, OUT_CLASS, OUT_SUITABILITY, OUT_RISK, UNKNOWN_SUITABILITY, UNKNOWN_RISK, OUTSIDE_AOI = range(7)
STATE = {
    IN: "in the opportunity space",
    OUT_CLASS: "out: suitability class not kept",
    OUT_SUITABILITY: "out: not eligible or not suitable",
    OUT_RISK: "out: excluded by a project-risk rule",
    UNKNOWN_SUITABILITY: "unknown: suitability not evaluated",
    UNKNOWN_RISK: "unknown: an excluding risk has no data",
    OUTSIDE_AOI: "outside the study area",
}
CLASS_NAMES = {3: ("low", "moderate", "high"), 4: ("low", "moderate", "high", "very high"),
               5: ("very low", "low", "moderate", "high", "very high")}


def class_name(c: int, k: int) -> str:
    """The name of class c of k (1 is the lowest), as in the legend of the classes map."""
    return CLASS_NAMES[k][c - 1] if k in CLASS_NAMES else f"class {c}"


@dataclass
class Space:
    state: np.ndarray                    # uint8, codes in STATE
    classes: np.ndarray                  # suitability class of each cell, as in suitability.Classes
    k: int                               # number of classes above score 0
    keep: tuple[int, ...]                # the classes that form the space (1 is the lowest)
    candidate: np.ndarray                # True where the class is kept: the cells the risk rules decide on
    warnings: np.ndarray                 # number of "warn" flags raised on each cell
    warnings_unknown: np.ndarray         # number of "warn" rules with no data on each cell
    rules: dict[str, dict]               # the project-risk rules applied (those not ignored)
    notes: list[str] = field(default_factory=list)

    @property
    def inside(self) -> np.ndarray:
        return self.state == IN

    def counts(self) -> dict[str, int]:
        """Cells in each state. Cells outside the study area are left out."""
        return {STATE[s]: int((self.state == s).sum()) for s in STATE if s != OUTSIDE_AOI}


def kept_classes(keep: Sequence[int], n_classes: int, k: int) -> tuple[int, ...]:
    """The classes to keep when only k of the n_classes asked for could be told apart.

    Classes are counted from the top, so "the two highest of four" stays "the two highest of three".
    """
    return tuple(sorted({k - (n_classes - c) for c in keep if k - (n_classes - c) >= 1}))


def build(status: np.ndarray, classes: Classes, keep: Sequence[int], n_classes: int | None = None,
          flags: Mapping[str, np.ndarray] | None = None,
          rules: Mapping[str, Mapping[str, Any]] | None = None) -> Space:
    """One state per cell from the suitability states (Result.status), the classes and the project-risk flags.

    `keep` lists the classes that form the space, out of the `n_classes` the run asked for. `flags` holds one
    map per rule (1 flagged, 0 not, NaN unknown) and `rules` their actions. A rule that is not ignored and has
    no flag (its layer did not load) counts as unknown everywhere, and a note says so.
    """
    notes = []
    n_classes = n_classes or classes.k
    kept = kept_classes(keep, n_classes, classes.k)
    if classes.k != n_classes:
        notes.append(f"{n_classes} classes were asked for and {classes.k} could be told apart; kept from the "
                     f"top: {', '.join(class_name(c, classes.k) for c in kept) or 'none'}")
    if not kept:
        notes.append("no suitability class is kept: the opportunity space is empty")

    status = np.asarray(status)
    state = np.full(status.shape, OUTSIDE_AOI, dtype=np.uint8)
    state[np.isin(status, (NOT_ELIGIBLE, HARD_LIMIT))] = OUT_SUITABILITY
    state[np.isin(status, (NO_DATA, OUTSIDE_EVIDENCE))] = UNKNOWN_SUITABILITY
    scored = status == SCORED
    state[scored] = OUT_CLASS
    state[scored & (classes.classes == 0)] = OUT_SUITABILITY
    candidate = scored & np.isin(classes.classes, kept)

    rules = {v: dict(r) for v, r in (rules or {}).items() if r["action"] != "ignore"}
    flags = flags or {}
    for v, f in flags.items():
        if f.shape != status.shape:
            raise ValueError(f"{v}: its flag is {f.shape} and the grid is {status.shape}")
    for v in rules:
        if v not in flags:
            notes.append(f"{v}: no flag (its layer did not load), so the rule is unknown everywhere"
                         + ("; no cell can be confirmed in the space until it loads or the rule stops "
                            "excluding" if rules[v]["action"] == "exclude" else ""))
    unknown = np.full(status.shape, np.nan)

    def stack(action: str) -> np.ndarray:
        maps = [flags.get(v, unknown) for v, r in rules.items() if r["action"] == action]
        return np.stack(maps) if maps else np.zeros((0, *status.shape))

    excluding, warning = stack("exclude"), stack("warn")
    flagged = (excluding == 1).any(axis=0)
    no_data = np.isnan(excluding).any(axis=0)
    state[candidate] = IN
    state[candidate & no_data] = UNKNOWN_RISK
    state[candidate & flagged] = OUT_RISK
    return Space(state, classes.classes, classes.k, kept, candidate, (warning == 1).sum(axis=0),
                 np.isnan(warning).sum(axis=0), rules, notes)


# --------------------------------------------------------------------------- areas


def cell_area(grid: Grid) -> np.ndarray:
    """Area of every cell in km2. Cells get narrower away from the equator, so it changes by row."""
    return np.broadcast_to(grid.cell_area_km2()[:, None], grid.shape)


def areas(space: Space, grid: Grid, share: np.ndarray | None = None,
          where: np.ndarray | None = None) -> dict[str, Any]:
    """How much land is in each state, and what the opportunity space holds, in km2.

    `share` is the part of each cell with eligible land cover (eligibility.Eligibility.share). With it, the
    eligible area of the space counts only that part of each cell: a cell that is 60 % cropland adds 60 % of
    its area. `where` limits every number to some cells (one department, for example).
    """
    km2 = cell_area(grid)
    here = (space.state != OUTSIDE_AOI) & (True if where is None else where)
    eligible = km2 if share is None else km2 * np.nan_to_num(share)
    study = float(km2[here].sum())

    def total(cells: np.ndarray, of: np.ndarray = km2) -> float:
        return float(of[cells & here].sum())

    states = {STATE[s]: {"cells": int(((space.state == s) & here).sum()), "km2": total(space.state == s),
                         "share": total(space.state == s) / study if study else None}
              for s in STATE if s != OUTSIDE_AOI}
    inside = space.inside
    by_class = {class_name(c, space.k): {"cells": int((inside & here & (space.classes == c)).sum()),
                                         "km2": total(inside & (space.classes == c)),
                                         "eligible_km2": total(inside & (space.classes == c), eligible)}
                for c in sorted(space.keep, reverse=True)}
    n = np.minimum(space.warnings, 3)
    by_warnings = {label: total(inside & (n == i)) for i, label in enumerate(("0", "1", "2", "3 or more"))}
    return {"study_area_km2": study, "candidate_km2": total(space.candidate), "states": states,
            "space": {"cells": int((inside & here).sum()), "km2": total(inside),
                      "eligible_km2": total(inside, eligible), "by_class": by_class,
                      "by_warnings": by_warnings}}


def rule_effects(space: Space, flags: Mapping[str, np.ndarray], grid: Grid) -> list[dict[str, Any]]:
    """What each project-risk rule does to the candidate cells (those in a kept suitability class).

    For every rule, whatever its action: the candidate area it flags and the candidate area where it has no
    data. This is what would leave the space, or become unknown, if the rule were set to "exclude". A rule
    whose layer did not load has no flagged area (None) and is unknown on every candidate cell.
    """
    km2 = cell_area(grid)
    known_area = space.state != OUTSIDE_AOI
    candidates = float(km2[space.candidate].sum())
    rows = []
    for v, rule in space.rules.items():
        f = flags.get(v)
        row = {"variable": v, "action": rule["action"], "loaded": f is not None,
               "flagged_share_of_study_area": None, "candidate_km2": candidates,
               "candidate_flagged_km2": None, "candidate_unknown_km2": candidates}
        if f is not None:
            known = known_area & ~np.isnan(f)
            row["flagged_share_of_study_area"] = float((f[known] == 1).mean()) if known.any() else None
            row["candidate_flagged_km2"] = float(km2[space.candidate & (f == 1)].sum())
            row["candidate_unknown_km2"] = float(km2[space.candidate & np.isnan(f)].sum())
        rows.append(row)
    return rows


def by_unit(space: Space, grid: Grid, units, names: Sequence[str],
            share: np.ndarray | None = None) -> list[dict[str, Any]]:
    """The opportunity space in each admin unit of a GeoDataFrame, largest eligible area first.

    A cell belongs to the unit that holds its centre. `names` gives one label per row of `units`.
    """
    rows = []
    for i, name in enumerate(names):
        a = areas(space, grid, share, where=grid.mask(units.iloc[[i]]))
        s = a["states"]
        rows.append({"unit": name, "study_area_km2": a["study_area_km2"], "space_km2": a["space"]["km2"],
                     "eligible_km2": a["space"]["eligible_km2"],
                     "share_of_unit": a["space"]["km2"] / a["study_area_km2"] if a["study_area_km2"] else None,
                     "excluded_by_risk_km2": s[STATE[OUT_RISK]]["km2"],
                     "unknown_km2": s[STATE[UNKNOWN_SUITABILITY]]["km2"] + s[STATE[UNKNOWN_RISK]]["km2"]})
    return sorted(rows, key=lambda r: r["eligible_km2"], reverse=True)
