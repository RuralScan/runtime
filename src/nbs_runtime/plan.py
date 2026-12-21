"""plan(): say what is ready and what blocks a run, without touching any raster.

A hold blocks the run: the evidence checkout is missing or not at the pinned commit, a curve does not load, a
variable has no data source, a unit has no exact conversion, weights = "recipe" with a modulating variable
whose curve has no weight, the family has no limiting variable left, the project-risk rules do not load, or a
priority weight goes to a variable that has no data. A warning is something to keep in mind when reading the results.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import eligibility, units
from .hotspots import EFFECTS
from .opportunity import read_rules
from .project_risk import practice_rows, threats
from .recipes import (
    RECIPES_ROOT,
    ROLES_PATH,
    Family,
    RecipeError,
    evidence_changes,
    evidence_problems,
    load_family,
)
from .runconfig import RunConfig
from .space import class_name
from .variables import BY_ID
from .workflow import risk_rules

# above this many cells at the chosen resolution, a laptop run or Earth Engine is likely to struggle
CELL_WARNING = 20_000_000
# T3 sensitivities that warn, most severe first
SEVERITY = ["very_high", "high", "moderate", "low"]


@dataclass
class Plan:
    nbs: str
    family_name: str
    config_fingerprint: str = ""
    aoi_fingerprint: str = ""
    family: Family | None = None
    holds: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.holds

    def manifest(self) -> dict[str, Any]:
        return {"holds": self.holds, "warnings": self.warnings,
                "config_fingerprint": self.config_fingerprint, "aoi_fingerprint": self.aoi_fingerprint}


def plan(config: RunConfig | Path | str, recipes_root: Path | str = RECIPES_ROOT,
         roles_path: Path | str = ROLES_PATH) -> Plan:
    cfg = config if isinstance(config, RunConfig) else RunConfig.load(config)
    p = Plan(cfg.run.nbs, cfg.run.family, cfg.fingerprint(), cfg.aoi.fingerprint())
    p.holds += [f"config: {m}" for m in cfg.validate()]
    _opportunity_space(cfg, p)

    if Path(recipes_root) == RECIPES_ROOT:
        problems = evidence_problems()
        p.holds += [f"evidence: {m}" for m in problems]
        if problems:
            return p
        p.warnings += [f"evidence: {f} differs from the pinned commit (changed locally)" for f in evidence_changes()]
    try:
        fam = load_family(cfg.run.nbs, cfg.run.family, recipes_root, roles_path,
                          data_units={v.id: v.unit for v in BY_ID.values()})
    except RecipeError as e:
        p.holds.append(f"curves: {e}")
        return p
    p.family = fam

    for v, why in fam.skipped.items():
        p.warnings.append(f"curves: {v} left out ({why})")
    p.warnings += [f"curves: {n}" for n in fam.notes]
    for r in fam.recipes:
        spec = BY_ID.get(r.variable)
        if spec is None:
            p.holds.append(f"data: no table in config/variables.toml for {r.variable!r}")
        elif units.converter(spec.unit, r.unit) is None:
            p.holds.append(f"data: {r.variable} curve is in {r.unit!r} but the data is in {spec.unit!r}, "
                           "and there is no exact conversion (units.py)")
        elif not units.same(spec.unit, r.unit):
            p.warnings.append(f"units: {r.variable} {units.describe(spec.unit, r.unit)}")
    if cfg.run.weights == "recipe" and fam.unweighted:
        p.holds.append(f"weights: the curves give no weight for {', '.join(fam.unweighted)} (modulating); "
                       "set weights = \"equal\" or wait for the evidence to give them")
    hard = [r.variable for r in fam.recipes if any(b is not None for b in r.limits)]
    if hard and cfg.run.outside != "evidence":
        p.warnings.append(f"hard limits in the curves of {', '.join(hard)} are NOT applied "
                          f"(outside={cfg.run.outside!r}; 'evidence' applies them)")

    if not fam.limiting:
        # with nothing that can rule land out, L = 1 would score every cell as if it passed: incomplete, not a score
        p.holds.append("curves: no limiting variable left (no climate support), so the score would be incomplete")
    if not fam.modulating:
        p.warnings.append("no modulating variable: M = 1 everywhere and the weights do not matter")
    elif len(fam.modulating) < 2:
        p.warnings.append("one modulating variable: the weight sensitivity tests cannot change anything")
    ignored = [r.variable for r in fam.limiting if r.weight]
    if ignored:
        p.warnings.append(f"curve weight ignored for limiting variable(s): {', '.join(ignored)}")

    if cfg.aoi.kind == "bbox" and not cfg.aoi.source:
        p.warnings.append("aoi: a bounding box without a recorded source is a placeholder for the real boundary")
    if cfg.eligibility.mode == "skip":
        p.warnings.append("eligibility: SKIPPED, every cell is treated as eligible land cover")
    else:
        _land_cover(cfg, p, recipes_root)
    if cfg.run.outside == "clamp":
        p.warnings.append("outside='clamp': values beyond the evidence take the score of the nearest end node")
    if cfg.run.weights == "critic":
        p.warnings.append("weights: CRITIC, computed from the scores of this area's scored cells. They measure how "
                          "much each variable varies and disagrees with the others here, not how important it is, "
                          "and they change with the area, the eligible classes and the hard limits")
    elif cfg.run.weights != "recipe":
        p.warnings.append(f"weights: {cfg.run.weights}, not the weights in the curves")
    cells = cfg.aoi.estimated_cells(cfg.grid.resolution_m)
    if cells is not None and cells > CELL_WARNING:
        p.warnings.append(f"grid: about {cells:,} cells at {cfg.grid.resolution_m} m; consider a coarser grid")
    return p


def _land_cover(cfg: RunConfig, p: Plan, recipes_root: Path | str) -> None:
    """Where the eligible land-cover classes come from."""
    e = cfg.eligibility
    found = eligibility.from_evidence(cfg.run.nbs, cfg.run.family, recipes_root)
    if e.classes_from == "evidence":
        p.warnings.append(f"eligibility: land-cover classes {list(e.classes)} from the evidence's land_cover.json")
    elif e.classes_from == "run file" and found:
        p.warnings.append(f"eligibility: land-cover classes {list(e.classes)} set in the run file, not the "
                          f"{list(found[0])} of the evidence's land_cover.json")
    else:
        p.warnings.append(f"eligibility: no land-cover classes in the evidence for this family, so the default "
                          f"classes {list(e.classes)} are used")


def _opportunity_space(cfg: RunConfig, p: Plan) -> None:
    """The choices that shape the opportunity space: the classes kept and the rules that exclude."""
    try:
        rules = risk_rules(cfg.project_risk.actions)
    except (OSError, ValueError) as e:              # a rules file that does not parse is a ValueError too
        p.holds.append(f"project risk: {e}")
        return
    try:
        threat = threats(cfg.run.nbs, cfg.run.family)
    except OSError as e:
        p.warnings.append(f"project risk: no T3 threats to read the flags by ({e})")
        threat = {}
    # most severe damage first; "none" means the hazard does not harm the practice, so it gets no warning
    flagged = [h for h in rules if h in threat and rules[h]["action"] != "ignore"
               and threat[h]["sensitivity"] in SEVERITY]
    for hazard in sorted(flagged, key=lambda h: SEVERITY.index(threat[h]["sensitivity"])):
        t = threat[hazard]
        serious = " (serious)" if t["sensitivity"] in ("very_high", "high") else ""
        exposure = f" for {t['exposure']}" if t.get("exposure") else ""
        p.warnings.append(f"project risk{serious}: the threat of {hazard} to {cfg.run.nbs} is {t['sensitivity']}"
                          f"{exposure} ({t['confidence'].replace('_', ' ')} confidence; "
                          "why: evidence/runtime_inputs/t3/threats.csv)")
    excluding = [v for v, r in rules.items() if r["action"] == "exclude"]
    if excluding:
        p.warnings.append(f"project risk: cells flagged for {', '.join(excluding)} leave the opportunity space, and "
                          "cells where those layers have no data are left unknown")
    else:
        p.warnings.append("project risk: no rule excludes; every flag is a warning or is ignored")
    sp = cfg.space
    if not sp.edges:
        kept = ", ".join(class_name(c, sp.n_classes) for c in sorted(sp.keep))
        p.warnings.append(f"space: the {sp.n_classes} suitability classes are quantiles of this area, so the "
                          f"classes kept ({kept}) are the best land here, not an absolute level")
    try:
        variables = read_rules(cfg.country())
    except (OSError, ValueError) as e:
        p.holds.append(f"opportunity: {e}")
        return
    waiting = [r.label for r in variables.values() if not r.ready]
    if waiting:
        p.warnings.append(f"opportunity: {len(variables) - len(waiting)} of {len(variables)} variables can be "
                          f"classified; not assessed in this run: {', '.join(waiting)}")
    weighted = {v for v, w in cfg.priority.weights.items() if w > 0}
    if weighted - set(variables):
        p.holds.append(f"priority: no opportunity variable called {', '.join(sorted(weighted - set(variables)))}; "
                       f"they are {', '.join(variables)}")
    no_data = sorted(v for v in weighted & set(variables) if not variables[v].ready)
    if no_data:
        p.holds.append(f"priority: {', '.join(no_data)} cannot take a weight, because it has no data in this run; "
                       "give it 0")
    try:
        effects = practice_rows(EFFECTS, "priority", cfg.run.nbs, cfg.run.family)
    except OSError as e:
        p.holds.append(f"priority: no T6 effects to read ({e})")
        return
    for priority, row in effects.items():
        if row["effect"].endswith("_negative"):
            p.warnings.append(f"trade-off: {cfg.run.nbs} makes {priority} worse ({row['effect'].replace('_', ' ')}, "
                              f"{row['confidence'].replace('_', ' ')} confidence; why: "
                              "evidence/runtime_inputs/t6/weights.csv)")
    hotspot = f"a hotspot is a cell with a priority of {cfg.priority.threshold:g} or more"
    if not cfg.priority.weights and cfg.priority.start == "equal":
        p.warnings.append(f"priority: no weights given, so every variable assessed on most of the space counts the "
                          f"same; {hotspot}")
    elif not cfg.priority.weights:
        gaps = [v for v in variables if v not in effects or not float(effects[v]["weight"])]
        p.warnings.append("priority: no weights given, so they start from the evidence (T6, 0 to 3)"
                          + (f"; no graded benefit, so 0: {', '.join(gaps)}" if gaps else "") + f"; {hotspot}")
