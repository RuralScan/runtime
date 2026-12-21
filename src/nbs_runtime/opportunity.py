"""The variables that describe the opportunity space, each put into four classes.

Nine variables say what is in the opportunity space: drought, flooding, soil erosion, heat, poverty, food
insecurity, biodiversity, carbon and water stress. Each place is none (or very little), low, medium or
high for each of them, with the limits agreed in RuralScan/method and written in config/opportunity.toml.

    1. A limit is applied to the layer's own pixels where it has them (a 90 m flood map inside a 1 km
       cell), which gives the part of each cell in each class.
    2. The class of the cell is the most common class in its assessed part. A tie goes to the higher class.
    3. A cell is "not assessed" when its layer has no data there, when less than `min_share` of it could be
       assessed, or when no data is connected for the variable. Not assessed is never "none".

Nothing here weights or adds the variables: that is the priority step (priority.py).
"""
from __future__ import annotations

import csv
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

from .data.variables_loader import LoadContext, keeps_its_pixels, load_variable
from .grid import Grid
from .recipes import evidence_commit, pinned_commit
from .space import Space, cell_area
from .variables import BY_ID

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "opportunity.toml"
METHOD_DIR = ROOT / "method"
NOT_ASSESSED, NONE, LOW, MEDIUM, HIGH = -1, 0, 1, 2, 3
CLASS_NAMES = ("none", "low", "medium", "high")                     # the position is the class number
LABELS = {NOT_ASSESSED: "not assessed", NONE: "none or very little", LOW: "low", MEDIUM: "medium", HIGH: "high"}
_LIMIT = re.compile(r"\s*(>=|>)\s*(-?\d+(?:\.\d+)?)\s*")
_KEYS = {"label", "measure", "unit", "layer", "missing", "low", "medium", "high", "none", "below_low", "by",
         "min_share", "rule", "status", "decision", "note"}


@dataclass(frozen=True)
class Rule:
    variable: str
    label: str
    measure: str
    layer: str                                     # the layer of config/variables.toml; "" = no data connected
    limits: tuple[tuple[str, float], ...] = ()     # for low, medium and high: (">" or ">=", number)
    codes: tuple[tuple[float, ...], ...] = ()      # for none, low, medium and high: the category codes
    below_low: str = "none"                        # under the low limit: "none" or "not assessed"
    min_share: float = 0.5                         # part of a cell that must be assessed for it to get a class
    words: str = ""                                # the rule in words, for a variable built from two measures
    missing: str = ""                              # why the variable cannot be assessed, when it cannot
    status: str = ""
    decision: str = ""
    note: str = ""
    unit: str = ""                                 # the unit of the limits, for tables

    @property
    def ready(self) -> bool:
        """Whether there is a layer and a rule the code can apply."""
        return bool(self.layer) and bool(self.limits or self.codes) and not self.missing

    def describe(self) -> dict[str, str]:
        """The condition of each class, in words, for a table."""
        if self.codes:
            labels = BY_ID[self.layer].class_labels if self.layer in BY_ID else None
            name = lambda c: (labels or {}).get(int(c), f"{c:g}")
            return {cls: ", ".join(name(c) for c in codes) for cls, codes in zip(CLASS_NAMES, self.codes, strict=True)}
        if not self.limits:
            return dict.fromkeys(CLASS_NAMES, "")
        unit = f" {self.unit}" if self.unit else ""
        text = [f"{'over' if op == '>' else 'from'} {limit:.4g}{unit}" for op, limit in self.limits]
        op, limit = self.limits[0]
        none = f"{'up to' if op == '>' else 'under'} {limit:.4g}{unit}" if self.below_low == "none" else "(no such class)"
        return dict(zip(CLASS_NAMES, [none, *text], strict=True))


def _limit(variable: str, name: str, text: Any) -> tuple[str, float]:
    match = _LIMIT.fullmatch(text) if isinstance(text, str) else None
    if not match:
        raise ValueError(f"{variable}: {name} must be a limit such as \"> 5\" or \">= 5\"; got {text!r}")
    return match.group(1), float(match.group(2))


def method_problems(method_dir: Path | str = METHOD_DIR, config: Path | str = ROOT / "config" / "method.toml") -> list[str]:
    """Why the local method files cannot be trusted to be the pinned ones (empty when they are)."""
    if not (Path(method_dir) / "priority" / "classifications").is_dir():
        return [f"no method files in {method_dir}: run `uv run python scripts/pull_method.py`"]
    want, have = pinned_commit(config), evidence_commit(method_dir)
    if want and have and have != want:
        return [(f"method/ is at {have[:12]} but config/method.toml asks for {want[:12]}: "
                 "run `uv run python scripts/pull_method.py`")]
    return []


def income_group(country: str | None, method_dir: Path | str = METHOD_DIR) -> tuple[str | None, str]:
    """The World Bank income group of a country (LIC, LMC, UMC, HIC), or None and the reason."""
    if not country:
        return None, "the run does not name the country: set `country` under [opportunity] in the run file"
    table = Path(method_dir) / "priority" / "classifications" / "country_groups.csv"
    if not table.exists():
        return None, "the income group of each country is in the method files: run `uv run python scripts/pull_method.py`"
    with open(table, newline="", encoding="utf-8") as f:
        groups = {row["country_code"]: row["income_group"] for row in csv.DictReader(f)}
    if country.upper() not in groups:
        return None, f"{country} has no income group in {table.name}"
    return groups[country.upper()], ""


def read_rules(country: str | None = None, path: Path | str = CONFIG,
               method_dir: Path | str = METHOD_DIR) -> dict[str, Rule]:
    """The rules of config/opportunity.toml. `country` (ISO3) picks the limits that depend on the country."""
    rules = {}
    for variable, entry in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
        entry, missing = dict(entry), entry.get("missing", "")
        if "by" in entry:
            if entry["by"] != "income_group":
                raise ValueError(f"{variable}: `by` can only be \"income_group\"; got {entry['by']!r}")
            group, why = income_group(country, method_dir)
            limits = entry.pop("income_group", {})
            if group in limits:
                entry |= limits[group]
            else:
                missing = why or f"no limits are agreed for the income group of {country} ({group})"
        unknown = set(entry) - _KEYS
        if unknown:
            raise ValueError(f"{variable}: unknown keys {sorted(unknown)} in {Path(path).name}")
        layer = entry.get("layer", "")
        if layer and layer not in BY_ID:
            raise ValueError(f"{variable}: its layer {layer!r} is not in config/variables.toml")
        if entry.get("below_low", "none") not in ("none", "not assessed"):
            raise ValueError(f"{variable}: below_low is \"none\" or \"not assessed\"; got {entry['below_low']!r}")
        limits, codes = (), ()
        steps = [entry.get(name) for name in ("low", "medium", "high")]
        if all(isinstance(s, list) for s in steps):
            codes = tuple(tuple(float(c) for c in entry.get(name, [])) for name in CLASS_NAMES)
        elif any(s is not None for s in steps):
            limits = tuple(_limit(variable, name, s) for name, s in zip(CLASS_NAMES[1:], steps, strict=True))
            if any(a[1] > b[1] for a, b in pairwise(limits)):
                raise ValueError(f"{variable}: the low, medium and high limits must not decrease")
        if not (limits or codes or entry.get("rule") or missing):
            raise ValueError(f"{variable}: needs low, medium and high, or `rule` in words")
        if not layer and not missing:
            raise ValueError(f"{variable}: without a layer, `missing` must say why")
        min_share = float(entry.get("min_share", 0.5))
        if not 0 < min_share <= 1:
            raise ValueError(f"{variable}: min_share must be over 0 and at most 1; got {min_share}")
        rules[variable] = Rule(variable, entry.get("label", variable), entry.get("measure", ""), layer, limits, codes,
                               entry.get("below_low", "none"), min_share, entry.get("rule", ""), missing,
                               entry.get("status", ""), entry.get("decision", ""), entry.get("note", ""),
                               entry.get("unit", ""))
    return rules


# --------------------------------------------------------------------------- classes


def classify_values(values: np.ndarray, rule: Rule) -> np.ndarray:
    """The class of each value: -1 not assessed, 0 none, 1 low, 2 medium, 3 high. NaN is not assessed."""
    values = np.asarray(values, dtype=float)
    known = ~np.isnan(values)
    out = np.full(values.shape, NOT_ASSESSED, dtype=np.int8)
    if rule.codes:
        for cls, codes in enumerate(rule.codes):
            out[known & np.isin(values, codes)] = cls
        return out
    if not rule.limits:
        return out
    with np.errstate(invalid="ignore"):
        reached = sum(((values > limit) if op == ">" else (values >= limit)).astype(int) for op, limit in rule.limits)
    out[known] = reached[known]                                  # the limits are nested: passing two is "medium"
    if rule.below_low != "none":
        out[known & (reached == 0)] = NOT_ASSESSED
    return out


def cell_classes(shares: np.ndarray, min_share: float = 0.5) -> np.ndarray:
    """One class per cell from the part of it in each class (4, rows, columns).

    The most common class of the assessed part; a tie goes to the higher class. Not assessed where the cell
    has no data or less than `min_share` of it is assessed.
    """
    filled = np.nan_to_num(shares, nan=0.0)
    assessed = filled.sum(axis=0)
    best = (len(CLASS_NAMES) - 1) - np.argmax(filled[::-1], axis=0)
    known = ~np.isnan(shares).any(axis=0) & (assessed > 0) & (assessed >= min_share - 1e-9)
    return np.where(known, best, NOT_ASSESSED).astype(np.int8)


@dataclass
class Classified:
    rule: Rule
    classes: np.ndarray                        # -1 not assessed, 0 none, 1 low, 2 medium, 3 high
    shares: np.ndarray | None = None           # (4, rows, columns): the part of each cell in each class
    reason: str = ""                           # why nothing is assessed, when the variable has no map
    origin: str = ""                           # where the layer came from
    dataset: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def assessed(self) -> bool:
        return self.shares is not None

    def record(self) -> dict[str, Any]:
        """What was applied and where the data came from, for the manifest of a run."""
        r = self.rule
        return {"label": r.label, "measure": r.measure, "unit": r.unit, "layer": r.layer,
                "limits": [list(x) for x in r.limits],
                "codes": [list(x) for x in r.codes], "below_low": r.below_low, "min_share": r.min_share,
                "status": r.status, "decision": r.decision, "note": r.note, "assessed": self.assessed,
                "reason": self.reason, "dataset": self.dataset, "origin": self.origin, "notes": self.notes}


def _shares_on_pixels(rule: Rule, ctx: LoadContext) -> tuple[np.ndarray, Any]:
    """The part of each cell in each class, with the limits applied to the layer's own pixels."""
    spec = BY_ID[rule.layer]

    def outside(**limits: float):
        data = load_variable(spec, ctx, **limits)                # the share of the cell outside the limits
        if not data.ok:
            raise RuntimeError(data.error)
        return data

    if rule.codes:                                               # the share on each code, added up by class
        on_code = {c: outside(above=c + 0.5, below=c - 0.5) for codes in rule.codes for c in codes}
        first = next(iter(on_code.values()))
        nothing = first.values * 0                               # 0, and NaN where the layer has no data
        return np.stack([sum((1 - on_code[c].values for c in codes), nothing) for codes in rule.codes]), first
    loaded = [outside(above=limit) if op == ">" else outside(below=limit) for op, limit in rule.limits]
    low, medium, high = (d.values if op == ">" else 1 - d.values for d, (op, _) in zip(loaded, rule.limits, strict=True))
    under = 1 - low if rule.below_low == "none" else low * 0     # the part under the low limit is unassessed
    return np.clip(np.stack([under, low - medium, medium - high, high]), 0, 1), loaded[0]


def _shares_on_cells(rule: Rule, ctx: LoadContext) -> tuple[np.ndarray, Any]:
    """The same for a layer with no pixels of its own (an average of years, a value per area): 1 for its class."""
    data = load_variable(BY_ID[rule.layer], ctx)
    if not data.ok:
        raise RuntimeError(data.error)
    classes = classify_values(data.values, rule)
    shares = np.stack([(classes == c).astype(float) for c in range(len(CLASS_NAMES))])
    shares[:, np.isnan(data.values)] = np.nan
    return shares, data


def classify(rules: Mapping[str, Rule], ctx: LoadContext, inside: np.ndarray | None = None,
             buffers: Mapping[str, float] | None = None) -> dict[str, Classified]:
    """Every variable on the grid. A variable without data, or whose layer fails, is not assessed and says why.

    `inside` (True in the study area) leaves the cells outside it not assessed. `buffers` (variable -> metres, from
    the run file) classes a cell on the area within that distance, for a benefit felt nearby.
    """
    out = {}
    blank = np.full(ctx.grid.shape, NOT_ASSESSED, dtype=np.int8)
    for variable, rule in rules.items():
        if not rule.ready:
            out[variable] = Classified(rule, blank.copy(), reason=rule.missing or "its rule is only written in words")
            continue
        spec = BY_ID[rule.layer]
        try:
            shares, data = (_shares_on_pixels if keeps_its_pixels(spec) else _shares_on_cells)(rule, ctx)
        except Exception as exc:        # noqa: BLE001  one layer that fails must not stop the others
            out[variable] = Classified(rule, blank.copy(), reason=f"its layer did not load: {exc}",
                                       dataset=spec.dataset)
            continue
        if inside is not None:
            shares = np.where(inside, shares, np.nan)
        notes = list(data.notes)
        if not keeps_its_pixels(spec):
            notes.append("classified on the grid cells: the layer has no finer pixels of its own")
        buffer_m = (buffers or {}).get(variable, 0)
        cells = round(buffer_m / ctx.grid.resolution_m)
        if cells:      # the share of each class over the assessed cells around: outside the study area is not counted
            known = ~np.isnan(shares)
            size = (1, 2 * cells + 1, 2 * cells + 1)
            total = uniform_filter(np.where(known, shares, 0.0), size, mode="constant")
            count = uniform_filter(known.astype(float), size, mode="constant")
            shares = np.where(known, total / np.maximum(count, 1e-12), np.nan)
            notes.append(f"classed on the area within {cells} cells ({buffer_m:g} m), inside the study area")
        elif buffer_m:
            notes.append(f"the {buffer_m:g} m buffer is smaller than a cell, so it is not applied")
        out[variable] = Classified(rule, cell_classes(shares, rule.min_share), shares, origin=data.origin,
                                   dataset=spec.dataset, notes=notes)
    return out


# --------------------------------------------------------------------------- what is in the space


def areas(classified: Mapping[str, Classified], space: Space, grid: Grid) -> list[dict[str, Any]]:
    """For each variable, the area of the opportunity space in each class and the area not assessed, in km2."""
    km2 = cell_area(grid)
    inside = space.inside
    total = float(km2[inside].sum())
    rows = []
    for variable, c in classified.items():
        by_class = {LABELS[code]: float(km2[inside & (c.classes == code)].sum()) for code in (NONE, LOW, MEDIUM, HIGH)}
        not_assessed = float(km2[inside & (c.classes == NOT_ASSESSED)].sum())
        rows.append({"variable": variable, "label": c.rule.label, "assessed": c.assessed, "reason": c.reason,
                     "space_km2": total, "km2": by_class, "not_assessed_km2": not_assessed,
                     "assessed_share": (total - not_assessed) / total if total else None})
    return rows
