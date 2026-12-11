"""Read the suitability curves from the evidence repository, and the runtime's role table.

A curve is one JSON file per variable, ``evidence/t4/curves/<nbs>/<family>/<variable>.json``, fetched from
RuralScan/evidence at the commit in ``config/evidence.toml`` (``scripts/pull_evidence.py``). It carries the
suitability function (nodes ``x`` -> ``score``, interpolated linearly), the range where it holds
(``valid_range``) and, when the evidence gives one, the variable's weight. ``gates.json`` in the same folder
holds class gates and is not a curve.

``valid_range`` follows the evidence repository: a number is a hard limit (beyond it the land is unsuitable),
``"none"`` means there is no limit on that side, ``null`` means nobody stated one (the end score is held).
Here "none" is read as an infinite bound and null as None.

Roles are not part of the curve. They come from ``config/roles.toml`` and follow the methodology's rule: what a
project cannot change (climate) is *limiting*, what it can manage is *modulating*. Only modulating variables use
their weight; it is renormalised among them so that it sums to 1. A curve whose variable has no role is left
out of the family (and listed in ``Family.skipped``). The evidence flag ``limiting: true`` means "this curve has
a hard limit"; it is kept as ``Recipe.hard_limit`` and is NOT the limiting role.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from . import units

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = REPO_ROOT / "evidence"
EVIDENCE_CONFIG = REPO_ROOT / "config" / "evidence.toml"
RECIPES_ROOT = EVIDENCE_DIR / "t4" / "curves"
ROLES_PATH = REPO_ROOT / "config" / "roles.toml"
GATES_FILE = "gates.json"
NO_LIMIT = "none"                  # valid_range: no limit on that side

ROLES = ("limiting", "modulating")
SHAPES = ("linear",)
REQUIRED = ("practice", "family", "variable", "unit", "shape", "x", "score")
WEIGHT_MODES = ("recipe", "equal")


class RecipeError(ValueError):
    """A curve, the role table or a family is not usable."""


@dataclass(frozen=True)
class Recipe:
    practice: str
    family: str
    variable: str
    unit: str
    shape: str
    x: tuple[float, ...]
    score: tuple[float, ...]
    weight: float | None
    low: tuple[float, ...] | None
    high: tuple[float, ...] | None
    valid_range: tuple[float | None, float | None]   # number: hard limit; +-inf: no limit; None: not stated
    papers: tuple[str, ...]
    path: Path
    sha256: str
    hard_limit: bool | None = None     # the evidence's `limiting` flag: the curve has a hard limit
    pct_of_papers: float | None = None

    @property
    def limits(self) -> tuple[float | None, float | None]:
        """The finite hard limits only (None where there is none)."""
        return tuple(v if v is not None and math.isfinite(v) else None for v in self.valid_range)


# --------------------------------------------------------------------------- one recipe

def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _numbers(raw: dict, key: str, where: str) -> tuple[float, ...]:
    vals = raw[key]
    if not isinstance(vals, list) or not all(_is_number(v) for v in vals):
        raise RecipeError(f"{where}: '{key}' must be a list of finite numbers")
    return tuple(float(v) for v in vals)


def load_recipe(path: Path | str) -> Recipe:
    path = Path(path)
    where = str(path)
    data = path.read_bytes()
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as e:
        raise RecipeError(f"{where}: not valid JSON ({e})") from e
    if not isinstance(raw, dict):
        raise RecipeError(f"{where}: expected a JSON object")

    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        raise RecipeError(f"{where}: missing {', '.join(missing)}")
    for k in ("practice", "family", "variable", "unit", "shape"):
        if not isinstance(raw[k], str) or not raw[k]:
            raise RecipeError(f"{where}: '{k}' must be a non-empty string")
    if raw["shape"] not in SHAPES:
        raise RecipeError(f"{where}: shape {raw['shape']!r} is not supported (only {SHAPES})")

    # the file must sit where it says it belongs
    if path.stem.split("__")[0] != raw["variable"]:      # slope__degrees.json is a second curve for slope
        raise RecipeError(f"{where}: file name does not match variable {raw['variable']!r}")
    if path.parent.name != raw["family"] or path.parent.parent.name != raw["practice"]:
        raise RecipeError(
            f"{where}: folder must be <practice>/<family> = {raw['practice']}/{raw['family']}"
        )

    x = _numbers(raw, "x", where)
    score = _numbers(raw, "score", where)
    if len(x) < 2:
        raise RecipeError(f"{where}: a linear function needs at least two nodes")
    if len(score) != len(x):
        raise RecipeError(f"{where}: 'x' has {len(x)} nodes but 'score' has {len(score)}")
    if any(b <= a for a, b in pairwise(x)):
        raise RecipeError(f"{where}: 'x' must be strictly increasing")
    if any(not 0.0 <= s <= 1.0 for s in score):
        raise RecipeError(f"{where}: every score must be between 0 and 1")

    low = high = None
    for key in ("low", "high"):
        if key in raw and raw[key] is not None:
            band = _numbers(raw, key, where)
            if len(band) != len(x):
                raise RecipeError(f"{where}: '{key}' must have one value per node")
            if any(not 0.0 <= s <= 1.0 for s in band):
                raise RecipeError(f"{where}: every '{key}' value must be between 0 and 1")
            low, high = (band, high) if key == "low" else (low, band)
    if low and any(lo > s + 1e-9 for lo, s in zip(low, score, strict=True)):
        raise RecipeError(f"{where}: 'low' is above 'score' at some node")
    if high and any(hi < s - 1e-9 for hi, s in zip(high, score, strict=True)):
        raise RecipeError(f"{where}: 'high' is below 'score' at some node")

    weight = raw.get("weight")
    if isinstance(weight, list):
        raise RecipeError(f"{where}: 'weight' must be a number, not a list")
    if weight is not None:
        if not _is_number(weight) or weight < 0:
            raise RecipeError(f"{where}: 'weight' must be a number >= 0")
        weight = float(weight)

    vr = raw.get("valid_range", [None, None])
    if not (isinstance(vr, list) and len(vr) == 2 and all(v is None or v == NO_LIMIT or _is_number(v) for v in vr)):
        raise RecipeError(f"{where}: 'valid_range' must be [min, max], each a number, \"none\" or null")
    lo = -math.inf if vr[0] == NO_LIMIT else (None if vr[0] is None else float(vr[0]))
    hi = math.inf if vr[1] == NO_LIMIT else (None if vr[1] is None else float(vr[1]))

    hard = raw.get("limiting")
    if hard is not None and not isinstance(hard, bool):
        raise RecipeError(f"{where}: 'limiting' must be true, false or absent")
    pct = raw.get("pct_of_papers")
    pct = float(pct) if _is_number(pct) else None

    papers = raw.get("papers", [])
    if not isinstance(papers, list) or not all(isinstance(p, str) for p in papers):
        raise RecipeError(f"{where}: 'papers' must be a list of strings")

    return Recipe(
        practice=raw["practice"], family=raw["family"], variable=raw["variable"],
        unit=raw["unit"], shape=raw["shape"], x=x, score=score, weight=weight,
        low=low, high=high, valid_range=(lo, hi), papers=tuple(papers), path=path,
        sha256=hashlib.sha256(data).hexdigest(), hard_limit=hard, pct_of_papers=pct,
    )


# --------------------------------------------------------------------------- roles

def load_roles(nbs: str, path: Path | str = ROLES_PATH) -> dict[str, str]:
    """Roles for one NbS: the [default] table, overridden by the table named after the NbS."""
    path = Path(path)
    if not path.exists():
        raise RecipeError(f"role table not found: {path}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    roles = {**data.get("default", {}), **data.get(nbs, {})}
    bad = {v: r for v, r in roles.items() if r not in ROLES}
    if bad:
        raise RecipeError(f"{path}: unknown role(s) {bad}; use one of {ROLES}")
    return roles


# --------------------------------------------------------------------------- the evidence checkout

def evidence_commit(evidence_dir: Path | str = EVIDENCE_DIR) -> str | None:
    """The commit the local evidence checkout is at (None if there is none)."""
    try:
        out = subprocess.run(["git", "-C", str(evidence_dir), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def pinned_commit(config: Path | str = EVIDENCE_CONFIG) -> str | None:
    """The commit config/evidence.toml asks for."""
    path = Path(config)
    if not path.exists():
        return None
    return tomllib.loads(path.read_text(encoding="utf-8")).get("commit")


def evidence_problems(root: Path | str = RECIPES_ROOT, evidence_dir: Path | str = EVIDENCE_DIR,
                      config: Path | str = EVIDENCE_CONFIG) -> list[str]:
    """Why the local curves cannot be trusted to be the pinned ones (empty when they are)."""
    if not Path(root).is_dir():
        return [f"no curves in {root}: run `uv run python scripts/pull_evidence.py`"]
    want, have = pinned_commit(config), evidence_commit(evidence_dir)
    if want and have and have != want:
        return [(f"evidence/ is at {have[:12]} but config/evidence.toml asks for {want[:12]}: "
                 "run `uv run python scripts/pull_evidence.py`")]
    return []


# --------------------------------------------------------------------------- one family

@dataclass(frozen=True)
class Gate:
    """A pass/fail cut-off from gates.json: outside [min, max] the land is ruled out (S = 0)."""
    variable: str
    unit: str
    limits: tuple[float | None, float | None]

    @property
    def label(self) -> str:
        low, high = self.limits
        bounds = (f"{low:g} to {high:g}" if low is not None and high is not None
                  else f">= {low:g}" if low is not None else f"<= {high:g}")
        return f"{self.variable} {bounds} {self.unit}"


def load_gates(folder: Path) -> tuple[tuple[Gate, ...], tuple[str, ...]]:
    """The threshold gates in a family's gates.json, and why each other gate cannot be applied."""
    path = folder / GATES_FILE
    if not path.exists():
        return (), ()
    gates, not_applied = [], []
    for g in json.loads(path.read_text(encoding="utf-8"))["gates"]:
        if g["type"] == "threshold":
            gates.append(Gate(g["variable"], g["unit"], (g.get("min"), g.get("max"))))
        elif g["type"] == "classes":
            not_applied.append(f"{g['variable']} classes: NOT applied, the papers' wording has no lookup to a dataset's classes")
        else:
            not_applied.append(f"{g['name']}: NOT applied, an expert rule with no data ({g.get('status', 'no status')})")
    return tuple(gates), tuple(not_applied)


@dataclass(frozen=True)
class Family:
    """The curves of one <nbs>/<family> folder that have a role, with their roles."""

    nbs: str
    family: str
    recipes: tuple[Recipe, ...]
    roles: Mapping[str, str]
    skipped: Mapping[str, str] = field(default_factory=dict)   # variable -> why it is not used
    notes: tuple[str, ...] = ()
    gates: tuple[Gate, ...] = ()                 # threshold gates, applied like hard limits
    gates_not_applied: tuple[str, ...] = ()      # class and expert gates the runtime cannot apply, and why

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(r.variable for r in self.recipes)

    @property
    def gate_variables(self) -> tuple[str, ...]:
        """Variables a gate needs that no curve brings."""
        return tuple(dict.fromkeys(g.variable for g in self.gates if g.variable not in self.variables))

    def layer_unit(self, variable: str) -> str:
        """The unit a variable's layer is in: its curve's, or else its first gate's."""
        if variable in self.variables:
            return self.recipe(variable).unit
        return next(g.unit for g in self.gates if g.variable == variable)

    def recipe(self, variable: str) -> Recipe:
        for r in self.recipes:
            if r.variable == variable:
                return r
        raise KeyError(variable)

    def by_role(self, role: str, drop: tuple[str, ...] = ()) -> tuple[Recipe, ...]:
        return tuple(r for r in self.recipes if self.roles[r.variable] == role and r.variable not in drop)

    @property
    def limiting(self) -> tuple[Recipe, ...]:
        return self.by_role("limiting")

    @property
    def modulating(self) -> tuple[Recipe, ...]:
        return self.by_role("modulating")

    @property
    def unweighted(self) -> tuple[str, ...]:
        """Modulating variables whose curve has no weight: `weights="recipe"` cannot run with them."""
        return tuple(r.variable for r in self.modulating if r.weight is None)

    def modulating_weights(self, mode: str = "recipe", drop: tuple[str, ...] = ()) -> dict[str, float]:
        """Weights of the modulating variables, summing to 1. 'equal' gives each the same weight."""
        if mode not in WEIGHT_MODES:
            raise ValueError(f"weight mode must be one of {WEIGHT_MODES}")
        mods = self.by_role("modulating", drop)
        if not mods:
            return {}
        if mode == "equal":
            return {r.variable: 1.0 / len(mods) for r in mods}
        missing = [r.variable for r in mods if r.weight is None]
        if missing:
            raise RecipeError(f"{self.nbs}/{self.family}: modulating variable(s) without weight in the curves: "
                              f"{', '.join(missing)}. Use weights = \"equal\" until the evidence gives them.")
        total = sum(r.weight for r in mods)
        if total <= 0:
            raise RecipeError(f"{self.nbs}/{self.family}: the modulating weights sum to 0")
        return {r.variable: r.weight / total for r in mods}

    def manifest(self) -> dict[str, Any]:
        """What a run must record about its inputs."""
        try:
            recipe_weights: dict[str, float] | None = self.modulating_weights("recipe")
        except RecipeError:
            recipe_weights = None
        return {
            "nbs": self.nbs,
            "family": self.family,
            "evidence": {"repo_commit": evidence_commit(), "pinned_commit": pinned_commit()},
            "curves": {r.variable: {"file": r.path.name, "sha256": r.sha256, "unit": r.unit,
                                    "valid_range": [_json_bound(b) for b in r.valid_range],
                                    "hard_limit": r.hard_limit} for r in self.recipes},
            "skipped": dict(self.skipped),
            "notes": list(self.notes),
            "roles": {v: self.roles[v] for v in self.variables},
            "weights_in_curves": {r.variable: r.weight for r in self.recipes},
            "modulating_weights": recipe_weights,
            "gates": {g.label: {"variable": g.variable, "unit": g.unit, "limits": list(g.limits)} for g in self.gates},
            "gates_not_applied": list(self.gates_not_applied),
        }


def _json_bound(b: float | None):
    if b is None:
        return None
    return b if math.isfinite(b) else NO_LIMIT


def _curve_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.json") if p.name != GATES_FILE)


def discover(root: Path | str = RECIPES_ROOT) -> dict[tuple[str, str], list[Path]]:
    """Every <nbs>/<family> folder under root and its curve files (gates.json left out)."""
    root = Path(root)
    found: dict[tuple[str, str], list[Path]] = {}
    for folder in sorted(p for p in root.glob("*/*") if p.is_dir()):
        files = _curve_files(folder)
        if files:
            found[(folder.parent.name, folder.name)] = files
    return found


def _pick(variants: list[Recipe], unit: str | None) -> Recipe:
    """One curve per variable: the one in the data's unit, else the one without a suffix in its file name."""
    if unit is not None:
        for r in variants:
            if units.same(r.unit, unit):
                return r
    plain = [r for r in variants if "__" not in r.path.stem]
    return (plain or variants)[0]


def load_family(nbs: str, family: str, root: Path | str = RECIPES_ROOT,
                roles_path: Path | str = ROLES_PATH, data_units: Mapping[str, str] | None = None) -> Family:
    """The curves of one family that have a role.

    data_units  variable -> unit of its data (config/variables.toml). When a variable has two curves
                (slope.json in percent, slope__degrees.json in degrees), the one in the data's unit is used.
    """
    folder = Path(root) / nbs / family
    files = _curve_files(folder) if folder.is_dir() else []
    if not files:
        hint = " (run `uv run python scripts/pull_evidence.py`)" if Path(root) == RECIPES_ROOT else ""
        raise RecipeError(f"no curves in {folder}{hint}")
    loaded = [load_recipe(p) for p in files]
    roles = load_roles(nbs, roles_path)

    by_var: dict[str, list[Recipe]] = {}
    for r in loaded:
        by_var.setdefault(r.variable, []).append(r)
    chosen, skipped, notes = [], {}, []
    for v, variants in by_var.items():
        if v not in roles:
            skipped[v] = f"no role in {Path(roles_path).name}"
            continue
        r = _pick(variants, (data_units or {}).get(v))
        if len(variants) > 1:
            others = ", ".join(x.path.name for x in variants if x is not r)
            notes.append(f"{v}: using {r.path.name} ({r.unit}); also in the folder: {others}")
        chosen.append(r)
    if not chosen:
        raise RecipeError(f"{nbs}/{family}: no curve has a role in {roles_path}")
    gates, not_applied = load_gates(folder)
    return Family(nbs, family, tuple(chosen), {r.variable: roles[r.variable] for r in chosen},
                  skipped, tuple(notes), gates, not_applied)


def validate_all(root: Path | str = RECIPES_ROOT, roles_path: Path | str = ROLES_PATH) -> list[str]:
    """Load every family; return the problems found (empty means every curve file is readable)."""
    problems = []
    for nbs, family in discover(root):
        try:
            load_family(nbs, family, root, roles_path)
        except RecipeError as e:
            problems.append(str(e))
    return problems


def describe_roles(root: Path | str = RECIPES_ROOT, roles_path: Path | str = ROLES_PATH) -> dict[str, str]:
    """variable -> where it is used, e.g. "agroforestry/cross_family: limiting" (families that fail are skipped)."""
    out: dict[str, list[str]] = {}
    for nbs, family in discover(root):
        try:
            fam = load_family(nbs, family, root, roles_path)
        except RecipeError:
            continue
        try:
            w = fam.modulating_weights()
        except RecipeError:
            w = {}
        for v in fam.variables:
            tag = f"modulating w={w[v]:.2f}" if v in w else fam.roles[v]
            out.setdefault(v, []).append(f"{nbs}/{family}: {tag}")
    return {v: "; ".join(t) for v, t in out.items()}
