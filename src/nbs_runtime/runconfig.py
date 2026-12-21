"""Run configuration: everything a person decides before a run, in one place.

A run is defined by a TOML file (config/runs/), optionally overridden by a dict (the notebook's
parameters cell). Unknown keys are an error, so a typo cannot silently fall back to a default.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from . import eligibility
from .aoi import AOI
from .curves import OUTSIDE
from .future import PERIODS, SCENARIOS
from .project_risk import ACTIONS
from .rasters import WORLDCOVER_CODES
from .suitability import WEIGHT_MODES

ELIGIBILITY_MODES = ("apply", "skip")
FILE_ORDER = ("local", "hf")
HF_MODES = ("stream", "download")


@dataclass(frozen=True)
class RunSpec:
    nbs: str = "agroforestry"            # folder under evidence/runtime_inputs/t4/curves
    family: str = "cross_family"         # folder under evidence/runtime_inputs/t4/curves/<nbs>
    weights: str = "recipe"              # "recipe" (curve weights renormalised), "equal" or "critic" (from the data)
    outside: str = "evidence"            # beyond the nodes: "evidence" (valid_range rule), "unknown" or "clamp"


@dataclass(frozen=True)
class GridSpec:
    resolution_m: int = 1000


@dataclass(frozen=True)
class EligibilitySpec:
    mode: str = "apply"                  # "apply" reads land cover; "skip" treats every cell as eligible
    classes: tuple[int, ...] = (20, 30, 40)  # ESA WorldCover classes where the NbS can be implemented
    min_share: float = 0.5               # a cell is eligible when at least this share of it is in `classes`
    # where `classes` came from: "evidence" (the family's land_cover.json, when the run file sets none),
    # "run file", or "default" (no land-cover curve in the evidence for this family). Set when loading.
    classes_from: str = "default"


@dataclass(frozen=True)
class SpaceSpec:
    n_classes: int = 4                   # suitability classes above score 0: low, moderate, high, very high
    keep: tuple[int, ...] = (3, 4)       # the classes that form the opportunity space; 1 is the lowest
    edges: tuple[float, ...] = ()        # fixed class limits (n_classes + 1 scores); empty = quantiles of the area


@dataclass(frozen=True)
class ProjectRiskSpec:
    # variable -> "exclude" | "warn" | "ignore", in place of the action in config/project_risk.toml
    actions: dict[str, str] = field(default_factory=dict, hash=False)
    future_scenario: str = ""            # a CMIP6 scenario of future.py (ssp126, ssp370, ssp585); "" = today only
    future_period: str = "2041-2070"     # 2011-2040, 2041-2070 or 2071-2100


@dataclass(frozen=True)
class OpportunitySpec:
    country: str = ""                    # ISO3 code, for limits that depend on the country. An admin AOI says it itself
    exposure: bool = True                # count the people exposed to hazards the practice can reduce in the priority
                                         # (exposure.py); false: the hazard classes alone


@dataclass(frozen=True)
class PrioritySpec:
    # opportunity variable -> weight; empty = start from `start`, for every variable assessed on most of the space
    weights: dict[str, float] = field(default_factory=dict, hash=False)
    start: str = "evidence"              # with no weights: "evidence" (T6 for the practice, 0 to 3) or "equal"
    threshold: float = 0.66              # a cell of the space is a hotspot when its priority (0 to 1) reaches this


@dataclass(frozen=True)
class SensitivitySpec:
    n_draws: int = 300                   # Dirichlet draws of the modulating weights
    concentration: float = 50.0          # larger keeps the draws closer to the weights used
    seed: int = 20261124


@dataclass(frozen=True)
class DataSpec:
    order: tuple[str, ...] = ("local", "hf")    # where a dataset file is looked for, in this order
    hf_mode: str = "stream"                     # "stream" reads only the window; "download" whole files


@dataclass(frozen=True)
class RunConfig:
    run: RunSpec = field(default_factory=RunSpec)
    aoi: AOI = field(default_factory=AOI)
    grid: GridSpec = field(default_factory=GridSpec)
    eligibility: EligibilitySpec = field(default_factory=EligibilitySpec)
    space: SpaceSpec = field(default_factory=SpaceSpec)
    project_risk: ProjectRiskSpec = field(default_factory=ProjectRiskSpec)
    opportunity: OpportunitySpec = field(default_factory=OpportunitySpec)
    priority: PrioritySpec = field(default_factory=PrioritySpec)
    sensitivity: SensitivitySpec = field(default_factory=SensitivitySpec)
    data: DataSpec = field(default_factory=DataSpec)

    # ---- construction ----
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config section(s): {sorted(unknown)}")
        kw: dict[str, Any] = {}
        for name, sub in (("run", RunSpec), ("grid", GridSpec), ("sensitivity", SensitivitySpec),
                          ("project_risk", ProjectRiskSpec), ("opportunity", OpportunitySpec),
                          ("priority", PrioritySpec)):
            if name in d:
                kw[name] = _build(sub, d[name], name)
        if "space" in d:
            space = dict(d["space"])
            if "keep" in space:
                space["keep"] = tuple(int(c) for c in space["keep"])
            if "edges" in space:
                space["edges"] = tuple(float(e) for e in space["edges"])
            kw["space"] = _build(SpaceSpec, space, "space")
        if "eligibility" in d:
            e = dict(d["eligibility"])
            if "classes" in e:
                e["classes"] = tuple(int(c) for c in e["classes"])
                e["classes_from"] = "run file"
            kw["eligibility"] = _build(EligibilitySpec, e, "eligibility")
        if "classes" not in d.get("eligibility", {}):
            run = kw.get("run", RunSpec())
            found = eligibility.from_evidence(run.nbs, run.family)
            if found and found[0]:
                kw["eligibility"] = replace(kw.get("eligibility", EligibilitySpec()), classes=found[0],
                                            classes_from="evidence")
        if "data" in d:
            data = dict(d["data"])
            if "order" in data:
                data["order"] = tuple(data["order"])
            kw["data"] = _build(DataSpec, data, "data")
        if "aoi" in d:
            aoi = dict(d["aoi"])
            if aoi.get("bbox") is not None:
                aoi["bbox"] = tuple(float(v) for v in aoi["bbox"])
            if "notes" in aoi:
                aoi["notes"] = tuple(aoi["notes"])
            kw["aoi"] = _build(AOI, aoi, "aoi")
        return cls(**kw)

    @classmethod
    def load(cls, path: Path | str, overrides: dict[str, Any] | None = None) -> RunConfig:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(_merge(raw, overrides or {}))

    def country(self) -> str:
        """The country of the run (ISO3): that of an official boundary, else the one under [opportunity], else ""."""
        return ((self.aoi.admin_code or "")[:3] or self.opportunity.country).upper()

    # ---- output ----
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["aoi"]["bbox"] = list(self.aoi.bbox) if self.aoi.bbox else None
        d["aoi"]["notes"] = list(self.aoi.notes)
        d["eligibility"]["classes"] = list(self.eligibility.classes)
        d["space"]["keep"] = list(self.space.keep)
        d["space"]["edges"] = list(self.space.edges)
        d["data"]["order"] = list(self.data.order)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    # ---- validation (problems that make a run meaningless) ----
    def validate(self) -> list[str]:
        problems = list(self.aoi.validate())
        r, e, s = self.run, self.eligibility, self.sensitivity
        if not r.nbs or not r.family:
            problems.append("run.nbs and run.family are required")
        if r.weights not in WEIGHT_MODES:
            problems.append(f"run.weights must be one of {WEIGHT_MODES}")
        if r.outside not in OUTSIDE:
            problems.append(f"run.outside must be one of {OUTSIDE}")
        if self.grid.resolution_m <= 0:
            problems.append("grid.resolution_m must be positive")
        if e.mode not in ELIGIBILITY_MODES:
            problems.append(f"eligibility.mode must be one of {ELIGIBILITY_MODES}")
        if e.mode == "apply" and not e.classes:
            problems.append("eligibility.classes is empty: no land cover would be eligible")
        bad = [c for c in e.classes if c not in WORLDCOVER_CODES]
        if bad:
            problems.append(f"eligibility.classes has codes that are not ESA WorldCover classes: {bad}")
        if not 0 < e.min_share <= 1:
            problems.append("eligibility.min_share must be in (0, 1]")
        sp = self.space
        if sp.n_classes < 1:
            problems.append("space.n_classes must be at least 1")
        elif not sp.keep or len(set(sp.keep)) != len(sp.keep) or not all(1 <= c <= sp.n_classes for c in sp.keep):
            problems.append(f"space.keep must be classes from 1 to {sp.n_classes}, each once; got {list(sp.keep)}")
        if sp.edges and (len(sp.edges) != sp.n_classes + 1 or any(b <= a for a, b in zip(sp.edges, sp.edges[1:])) or
                         not 0 <= sp.edges[0] <= sp.edges[-1] <= 1):
            problems.append(f"space.edges must be {sp.n_classes + 1} increasing scores from 0 to 1, or empty")
        if self.opportunity.country and not (len(self.opportunity.country) == 3 and self.opportunity.country.isalpha()):
            problems.append(f"opportunity.country must be a three-letter country code; got {self.opportunity.country!r}")
        if not 0 < self.priority.threshold <= 1:
            problems.append(f"priority.threshold must be over 0 and at most 1; got {self.priority.threshold}")
        if any(not isinstance(w, (int, float)) or w < 0 for w in self.priority.weights.values()):
            problems.append(f"priority.weights must be numbers from 0 up; got {self.priority.weights}")
        if self.priority.start not in ("evidence", "equal"):
            problems.append(f"priority.start must be \"evidence\" or \"equal\"; got {self.priority.start!r}")
        pr = self.project_risk
        if pr.future_scenario and (pr.future_scenario not in SCENARIOS or pr.future_period not in PERIODS):
            problems.append(f"project_risk.future_scenario is one of {SCENARIOS} and future_period one of {PERIODS}; "
                            f"got {pr.future_scenario!r}, {pr.future_period!r}")
        bad = {v: a for v, a in self.project_risk.actions.items() if a not in ACTIONS}
        if bad:
            problems.append(f"project_risk.actions must be one of {ACTIONS}; got {bad}")
        if s.n_draws < 1:
            problems.append("sensitivity.n_draws must be at least 1")
        if s.concentration <= 0:
            problems.append("sensitivity.concentration must be positive")
        bad = [o for o in self.data.order if o not in FILE_ORDER]
        if bad:
            problems.append(f"data.order has unknown source(s): {bad}; use {FILE_ORDER}")
        if self.data.hf_mode not in HF_MODES:
            problems.append(f"data.hf_mode must be one of {HF_MODES}")
        return problems


def _build(cls: type, values: dict[str, Any], section: str):
    allowed = {f.name for f in fields(cls)}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown key(s) in [{section}]: {sorted(unknown)}")
    return cls(**values)


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out
