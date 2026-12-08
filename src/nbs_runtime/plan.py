"""plan(): say what is ready and what blocks a run, without touching any raster.

A hold blocks the run: the evidence checkout is missing or not at the pinned commit, a curve does not load, a
variable has no data source, a unit has no exact conversion, or weights = "recipe" with a modulating variable
whose curve has no weight. A warning is something to keep in mind when reading the results.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import units
from .recipes import RECIPES_ROOT, ROLES_PATH, Family, RecipeError, evidence_problems, load_family
from .runconfig import RunConfig
from .variables import BY_ID

# above this many cells at the chosen resolution, a laptop run or Earth Engine is likely to struggle
CELL_WARNING = 20_000_000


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

    if Path(recipes_root) == RECIPES_ROOT:
        problems = evidence_problems()
        p.holds += [f"evidence: {m}" for m in problems]
        if problems:
            return p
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
        p.warnings.append("no limiting variable: L = 1 everywhere")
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
