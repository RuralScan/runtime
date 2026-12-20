"""The variables we can look at for an area: where each one is read from, and how it is shown.

What a variable is called and where it comes from (its label, dataset, band, unit and unit conversion) is in
`config/variables.toml`, so the data behind a variable can be swapped without touching code. How it looks
(group, colours, plausible range) is in `DISPLAY` below, under four headings that read naturally in a notebook.

A curve from the evidence repository (evidence/runtime_inputs/t4/curves/<nbs>/<family>/<variable>.json, see
config/evidence.toml) is matched to its data by the variable id: every variable a run uses needs an entry in
config/variables.toml. The role a variable plays in the index (limiting or modulating) is NOT written here:
it is in config/roles.toml.
"""
from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GROUPS = ("Climate variables", "Soil", "Terrain and land", "Project risk", "Opportunity space")

# where a variable is read from
GEE = "gee"      # an Earth Engine asset
FILE = "file"    # a file: hf://datasets/..., s3://, https://, or a local path; a local copy wins (DataSpec.order)

METRES_PER_DEGREE = 111_320                # one degree at the equator

LAND_COVER_LABELS = {
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
    60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water",
    90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen",
}
LANDSLIDE_LABELS = {1: "Very low", 2: "Low", 3: "Medium", 4: "High"}
WATER_STRESS_LABELS = {-1: "Arid and low water use", 0: "Low", 1: "Low to medium", 2: "Medium to high",
                       3: "High", 4: "Extremely high"}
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


# How each variable looks. A variable that is only in config/variables.toml gets plain defaults.
DISPLAY: dict[str, dict[str, Any]] = {
    "annual_precipitation": {
        "group": "Climate variables",
        "subgroup": "Rainfall and temperature",
        "cmap": "Blues",
        "plausible": (0.0, 6000.0),
    },
    "mean_annual_temperature": {
        "group": "Climate variables",
        "subgroup": "Rainfall and temperature",
        "cmap": "coolwarm",
        "plausible": (-15.0, 35.0),
    },
    "mangrove_restoration_ease_index": {
        "group": "Terrain and land",
        "subgroup": "Land cover and vegetation",
        "cmap": "YlGn",
        "plausible": (0.0, 1.0),
    },
    "temperature_only_thermal_season_mean": {
        "group": "Climate variables",
        "subgroup": "Rainfall and temperature",
        "cmap": "coolwarm",
        "plausible": (0.9, 40.0),
    },
    "temperature_only_thermal_day_count": {
        "group": "Climate variables",
        "subgroup": "Rainfall and temperature",
        "cmap": "coolwarm",
        "plausible": (0.0, 365.0),
    },
    "aridity_index": {
        "group": "Climate variables",
        "subgroup": "Dryness",
        "cmap": "RdYlBu",
        "plausible": (0.0, 3.0),
    },
    "soil_ph": {
        "group": "Soil",
        "subgroup": "Fertility",
        "cmap": "RdYlGn",
        "plausible": (3.0, 10.0),
    },
    "soil_organic_carbon": {
        "group": "Soil",
        "subgroup": "Fertility",
        "cmap": "copper",
        "plausible": (0.0, 600.0),
    },
    "soil_drainage": {
        "group": "Soil",
        "subgroup": "Water",
        "cmap": "YlGnBu",
        "kind": "categorical",
        "plausible": (1.0, 7.0),
        "class_labels": DRAINAGE_LABELS,
    },
    "slope": {
        "group": "Terrain and land",
        "subgroup": "Topography",
        "cmap": "terrain",
        "plausible": (0.0, 90.0),
        "cost": "slow",
    },
    "elevation": {
        "group": "Terrain and land",
        "subgroup": "Topography",
        "cmap": "terrain",
        "plausible": (-450.0, 9000.0),
    },
    "land_cover": {
        "group": "Terrain and land",
        "subgroup": "Land cover and vegetation",
        "cmap": "tab20",
        "kind": "categorical",
        "class_labels": LAND_COVER_LABELS,
        "cost": "slow",
    },
    "tree_canopy_cover": {
        "group": "Terrain and land",
        "subgroup": "Land cover and vegetation",
        "cmap": "Greens",
        "plausible": (0.0, 100.0),
        "cost": "slow",
    },
    "ndvi": {
        "group": "Terrain and land",
        "subgroup": "Land cover and vegetation",
        "cmap": "YlGn",
        "plausible": (-1.0, 1.0),
    },
    "accessibility_travel_time": {
        "group": "Project risk",
        "subgroup": "Access and energy",
        "cmap": "magma",
        "plausible": (0.0, 20000.0),
    },
    "distance_to_road": {
        "group": "Project risk",
        "subgroup": "Access and energy",
        "cmap": "YlOrRd",
        "plausible": (0.0, 500.0),
    },
    "electrification_index": {
        "group": "Project risk",
        "subgroup": "Access and energy",
        "cmap": "inferno",
        "plausible": (0.0, 500.0),
    },
    "population": {
        "group": "Project risk",
        "subgroup": "Exposure",
        "cmap": "YlOrBr",
        "plausible": (0.0, 100000.0),
    },
    "road_density": {
        "group": "Project risk",
        "subgroup": "Exposure",
        "cmap": "Purples",
        "plausible": (0.0, 50.0),
    },
    "built_up": {
        "group": "Project risk",
        "subgroup": "Exposure",
        "cmap": "Greys",
        "plausible": (0.0, 1.0),
    },
    "protected_area_status": {
        "group": "Project risk",
        "subgroup": "Legal and protection",
        "cmap": "Purples",
        "plausible": (0.0, 1.0),
        "cost": "slow",
    },
    "conflict_fragility_index": {
        "group": "Project risk",
        "subgroup": "Security",
        "cmap": "Reds",
        "plausible": (0.0, 1000.0),
    },
    "flood_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "Blues",
        "plausible": (0.0, 50.0),
    },
    "coastal_flood_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "Blues",
        "plausible": (0.0, 20.0),
    },
    "fire_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "YlOrRd",
        "plausible": (0.0, 1.0),
    },
    "wind_cyclone_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "PuRd",
        "plausible": (0.0, 100.0),
    },
    "heat_stress_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "OrRd",
        "plausible": (0.0, 366.0),
    },
    "drought_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "YlOrBr_r",
        "plausible": (0.0, 1.0),
    },
    "volcano_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "Oranges",
        "plausible": (0.0, 50.0),
    },
    "landslide_hazard": {
        "group": "Project risk",
        "subgroup": "Hazards",
        "cmap": "YlOrBr",
        "kind": "categorical",
        "plausible": (1.0, 4.0),
        "class_labels": LANDSLIDE_LABELS,
    },
    "flood_hazard_land": {
        "group": "Opportunity space",
        "subgroup": "Hazards",
        "cmap": "Blues",
        "plausible": (0.0, 50.0),
    },
    "agricultural_drought_frequency": {
        "group": "Opportunity space",
        "subgroup": "Hazards",
        "cmap": "OrRd",
        "plausible": (0.0, 100.0),
    },
    "soil_loss": {
        "group": "Opportunity space",
        "subgroup": "Land",
        "cmap": "YlOrBr",
        "plausible": (0.0, 200.0),
    },
    "rural_poverty": {
        "group": "Opportunity space",
        "subgroup": "People",
        "cmap": "YlOrRd",
        "plausible": (0.0, 100.0),
    },
    "water_stress": {
        "group": "Opportunity space",
        "subgroup": "Water",
        "cmap": "YlGnBu",
        "kind": "categorical",
        "plausible": (-1.0, 4.0),
        "class_labels": WATER_STRESS_LABELS,
    },
}

CONFIG = Path(__file__).resolve().parents[2] / "config" / "variables.toml"
_LOAD_KEYS = ("label", "source", "band", "dataset", "unit", "stored_unit", "scale", "resample", "derive")


def read_catalog(path: Path | str = CONFIG) -> tuple[VarSpec, ...]:
    """The variables in a config file (config/variables.toml), each with how it is shown."""
    specs = []
    for var_id, entry in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
        source = entry["source"]
        is_gee = source.startswith("gee:")
        if ("stored_unit" in entry) != ("scale" in entry):
            raise ValueError(f"{var_id}: stored_unit and scale go together; one is missing")
        show = {"group": "Other", "subgroup": "Other", **DISPLAY.get(var_id, {})}
        specs.append(VarSpec(
            id=var_id, label=entry.get("label", var_id.replace("_", " ").capitalize()),
            source=GEE if is_gee else FILE, path=source.removeprefix("gee:"),
            dataset=entry.get("dataset", source), unit=entry.get("unit", ""), band=entry.get("band"),
            scale=entry.get("scale", 1.0),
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
