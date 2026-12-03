"""The variables we can look at for an area: where each one is read from, and how it is shown.

Where a variable comes from (its dataset, band and unit conversion) is in `config/variables.toml`, so the data
behind a variable can be swapped without touching code. How it is shown (label, group, colours, plausible range)
is in `DISPLAY` below. Groups follow how CIAT organises the variables (its `group_id`), collected under four
headings that read naturally in a notebook.

The role a variable plays in CIAT's package (a score, a gate, a mask, an operational scenario) is NOT written
here: it is read from the pinned package at run time (`contract_roles`), because those roles change when
CIAT publishes a new version.
"""
from __future__ import annotations

import tomllib
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GROUPS = ("Climate variables", "Soil", "Terrain and land", "Project risk")

# where a variable is read from
GEE = "gee"      # an Earth Engine asset
FILE = "file"    # a file: hf://datasets/..., s3://, https://, or a local path; a local copy wins (DataSpec.order)

METRES_PER_DEGREE = 111_320                # one degree at the equator

LAND_COVER_LABELS = {
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
    60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water",
    90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen",
}
DRAINAGE_LABELS = {
    1: "E: excessively drained", 2: "SE: somewhat excessively", 3: "W: well drained",
    4: "MW: moderately well", 5: "I: imperfectly drained", 6: "P: poorly drained", 7: "VP: very poorly drained",
}


@dataclass(frozen=True, kw_only=True)
class VarSpec:
    """One variable: how to load it (from config/variables.toml) and how to show it (DISPLAY)."""
    id: str
    label: str
    group: str
    subgroup: str
    unit: str
    source: str                        # GEE or FILE
    path: str                          # Earth Engine asset id, or file path
    dataset: str                       # the name shown for the data; the source itself when none is given
    band: str | None = None
    scale: float = 1.0                 # stored value x scale = value in `unit`
    resample: str = "average"          # rasterio name: "average" for continuous values, "mode" for class ids
    derive: str | None = None          # named derivation step (data/variables_loader.py); None = read as is
    params: Mapping[str, Any] = field(default_factory=dict)    # extra inputs of the derivation step
    cmap: str = "viridis"
    kind: str = "continuous"           # or "categorical"
    plausible: tuple[float, float] | None = None
    class_labels: Mapping[int, str] | None = None
    cost: str = "fast"                 # "fast" or "slow" (reads 30 m or 10 m data in Earth Engine)


# How each variable is shown. A variable that is only in config/variables.toml gets plain defaults.
# note: label and unit belong to the evidence variable list (VONT); read them from there once the runtime can.
DISPLAY: dict[str, dict[str, Any]] = {
    "annual_precipitation": {
        "label": "Annual precipitation",
        "group": "Climate variables",
        "subgroup": "Rainfall and temperature",
        "unit": "mm/year",
        "cmap": "Blues",
        "plausible": (0.0, 6000.0),
    },
    "mean_annual_temperature": {
        "label": "Mean annual temperature",
        "group": "Climate variables",
        "subgroup": "Rainfall and temperature",
        "unit": "degC",
        "cmap": "coolwarm",
        "plausible": (-15.0, 35.0),
    },
    "aridity_index": {
        "label": "Aridity index",
        "group": "Climate variables",
        "subgroup": "Dryness",
        "unit": "dimensionless",
        "cmap": "RdYlBu",
        "plausible": (0.0, 3.0),
    },
    "soil_ph": {
        "label": "Soil pH, 0-30 cm",
        "group": "Soil",
        "subgroup": "Fertility",
        "unit": "pH units",
        "cmap": "RdYlGn",
        "plausible": (3.0, 10.0),
    },
    "soil_organic_carbon": {
        "label": "Soil organic carbon, 0-30 cm",
        "group": "Soil",
        "subgroup": "Fertility",
        "unit": "g/kg",
        "cmap": "copper",
        "plausible": (0.0, 600.0),
    },
    "soil_drainage": {
        "label": "Soil drainage class",
        "group": "Soil",
        "subgroup": "Water",
        "unit": "class 1-7",
        "cmap": "YlGnBu",
        "kind": "categorical",
        "plausible": (1.0, 7.0),
        "class_labels": DRAINAGE_LABELS,
    },
    "slope": {
        "label": "Slope",
        "group": "Terrain and land",
        "subgroup": "Topography",
        "unit": "degrees",
        "cmap": "terrain",
        "plausible": (0.0, 90.0),
        "cost": "slow",
    },
    "land_cover": {
        "label": "Land cover (dominant class)",
        "group": "Terrain and land",
        "subgroup": "Land cover and vegetation",
        "unit": "class",
        "cmap": "tab20",
        "kind": "categorical",
        "class_labels": LAND_COVER_LABELS,
        "cost": "slow",
    },
    "tree_canopy_cover": {
        "label": "Tree canopy cover",
        "group": "Terrain and land",
        "subgroup": "Land cover and vegetation",
        "unit": "percent",
        "cmap": "Greens",
        "plausible": (0.0, 100.0),
        "cost": "slow",
    },
    "accessibility_travel_time": {
        "label": "Travel time to the nearest city",
        "group": "Project risk",
        "subgroup": "Access and energy",
        "unit": "minutes",
        "cmap": "magma",
        "plausible": (0.0, 20000.0),
    },
    "distance_to_road": {
        "label": "Distance to the nearest road",
        "group": "Project risk",
        "subgroup": "Access and energy",
        "unit": "km",
        "cmap": "YlOrRd",
        "plausible": (0.0, 500.0),
    },
    "electrification_index": {
        "label": "Night-time light (electrification proxy)",
        "group": "Project risk",
        "subgroup": "Access and energy",
        "unit": "nW/cm2/sr",
        "cmap": "inferno",
        "plausible": (0.0, 500.0),
    },
    "protected_area_status": {
        "label": "Share of the cell inside a protected area",
        "group": "Project risk",
        "subgroup": "Legal and protection",
        "unit": "share 0-1",
        "cmap": "Purples",
        "plausible": (0.0, 1.0),
        "cost": "slow",
    },
}

CONFIG = Path(__file__).resolve().parents[2] / "config" / "variables.toml"
_LOAD_KEYS = ("source", "band", "dataset", "stored_unit", "scale", "resample", "derive")


def read_catalog(path: Path | str = CONFIG) -> tuple[VarSpec, ...]:
    """The variables in a config file (config/variables.toml), each with how it is shown."""
    specs = []
    for var_id, entry in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
        source = entry["source"]
        is_gee = source.startswith("gee:")
        if ("stored_unit" in entry) != ("scale" in entry):
            raise ValueError(f"{var_id}: stored_unit and scale go together; one is missing")
        show = {"label": var_id.replace("_", " ").capitalize(), "group": "Other", "subgroup": "Other",
                "unit": "", **DISPLAY.get(var_id, {})}
        specs.append(VarSpec(
            id=var_id, source=GEE if is_gee else FILE, path=source.removeprefix("gee:"),
            dataset=entry.get("dataset", source), band=entry.get("band"), scale=entry.get("scale", 1.0),
            resample=entry.get("resample", "average"), derive=entry.get("derive"),
            params={k: v for k, v in entry.items() if k not in _LOAD_KEYS}, **show))
    return tuple(specs)


CATALOG: tuple[VarSpec, ...] = read_catalog()
BY_ID: dict[str, VarSpec] = {v.id: v for v in CATALOG}


def by_group() -> dict[str, dict[str, list[VarSpec]]]:
    """{group: {subgroup: [variables]}} in catalog order."""
    out: dict[str, dict[str, list[VarSpec]]] = {g: {} for g in GROUPS}
    for v in CATALOG:
        out.setdefault(v.group, {}).setdefault(v.subgroup, []).append(v)
    return out


def select(groups: tuple[str, ...] | list[str] | None = None, skip: tuple[str, ...] | list[str] = (),
           include_slow: bool = True) -> list[VarSpec]:
    """Variables of the chosen groups (all by default), without the ones in `skip`."""
    chosen = [v for v in CATALOG if (groups is None or v.group in groups) and v.id not in skip]
    return chosen if include_slow else [v for v in chosen if v.cost != "slow"]


def contract_roles(pkg) -> dict[str, list[str]]:
    """The role(s) each variable has in the pinned CIAT package, read at run time (never copied here)."""
    roles: dict[str, set[str]] = defaultdict(set)
    for row in pkg.rows.values():
        roles[row["variable"]].add(row["role"])
    return {k: sorted(v) for k, v in roles.items()}


def policy_variables(pkg, policy_id: str) -> set[str]:
    """The variables the approved policy actually uses: its scored criteria and its gates."""
    pol = pkg.policy(policy_id)
    ids = [c.rule_id for c in pol.criteria] + list(pol.gate_rule_ids)
    return {pkg.rows[i]["variable"] for i in ids}


ROLE_TEXT = {
    "suitability_score": "scores the index",
    "eligibility_gate": "host gate",
    "hard_exclusion": "legal mask",
    "operational_scenario": "operational (project risk)",
    "reference_only": "evidence only",
}


def role_text(var_id: str, roles: Mapping[str, list[str]], policy_vars: set[str] | None = None) -> str:
    """What a variable does in CIAT's package. With `policy_vars`, a score that the approved policy does not use
    is said so, instead of being called a score of the index."""
    if var_id not in roles:
        return "not in the package"
    parts = []
    for r in roles[var_id]:
        if r == "suitability_score" and policy_vars is not None:
            parts.append("scores the index (first-pass policy)" if var_id in policy_vars
                         else "a score in the package, not in the first-pass policy")
        else:
            parts.append(ROLE_TEXT.get(r, r))
    return ", ".join(parts)
