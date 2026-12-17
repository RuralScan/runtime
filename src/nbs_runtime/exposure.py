"""Hazard x exposure: the people, built-up land, roads and cropland in each hazard's area, and whether the practice can
reduce the hazard.

A hazard's area is the part of each cell its project-risk rule flags (config/project_risk.toml); a rule set to ignore
is left out. The amount exposed is that part times the people (or built-up land, roads, cropland) of the cell,
which assumes they are spread evenly over the cell. The practice can reduce a hazard when T6 in the evidence repository
gives it a weight above 0.
"""
import numpy as np

from . import eligibility
from .data.variables_loader import LoadContext, VariableData, load_variable
from .opportunity import CLASS_NAMES, HIGH, LOW, MEDIUM, NONE, NOT_ASSESSED, Classified, Rule
from .project_risk import practice_rows
from .recipes import EVIDENCE_DIR
from .space import OUTSIDE_AOI, cell_area
from .variables import BY_ID

EFFECTS = EVIDENCE_DIR / "runtime_inputs" / "t6" / "weights.csv"
EXPOSED = {                                      # what each hazard hurts
    "flood_hazard": ["population", "built_up", "roads"],
    "coastal_flood_hazard": ["population", "built_up", "roads"],
    "landslide_hazard": ["population", "built_up", "roads"],
    "wind_cyclone_hazard": ["population", "built_up"],
    "heat_stress_hazard": ["population"],
    "fire_hazard": ["population", "cropland"],
    "drought_hazard": ["cropland"],
}
UNITS = {"population": "people", "built_up": "km² built-up", "roads": "km of road", "cropland": "km² cropland"}
LAYERS = {"population": "population", "built_up": "built_up", "roads": "road_density"}   # per km2 of a cell
CROPLAND = 40                                    # ESA WorldCover
NO_RISK, RISK, REDUCIBLE = 0, 1, 2
CLASSES = {NO_RISK: "no exposed hazard", RISK: "climate risk", REDUCIBLE: "climate risk the practice can reduce"}

# An opportunity variable like the nine of config/opportunity.toml, so priority and hotspots weigh it. The run file
# switches it: [opportunity] exposure = false leaves the priority to the hazard classes alone.
PEOPLE_EXPOSED = Rule(
    "people_exposed", "People exposed to hazards the practice can reduce",
    "People in the area of the hazards the practice can reduce (T6), the most any one hazard reaches. log(1 + people), "
    "scaled from 0 (fewest) to 1 (most) over the cells of the opportunity space with anyone exposed: low up to 1/3, "
    "medium up to 2/3, high above. None where nobody is exposed.",
    layer="", unit="log people, 0-1", words="computed in exposure.py from GHSL population and the project-risk hazards",
    status="set by the project (Brayden Youngberg), 17 December 2026",
    decision="runtime: hazard x exposure, src/nbs_runtime/exposure.py")


def reducible(nbs: str, family: str, path=EFFECTS) -> set[str]:
    """The priorities of T6, hazards among them, that the practice can reduce."""
    return {priority for priority, row in practice_rows(path, "priority", nbs, family).items()
            if float(row["weight"]) > 0}


def load_amounts(ctx: LoadContext, land_cover: VariableData | None = None) -> dict[str, np.ndarray]:
    """People, km² of built-up land, km of road and km² of cropland in each cell. A layer that does not load is left
    out (the road file covers Haiti and the Dominican Republic only).
    `land_cover`: the layer the run already loaded for eligibility, if it did."""
    area = cell_area(ctx.grid)
    amounts = {}
    for name, variable in LAYERS.items():
        layer = load_variable(BY_ID[variable], ctx)
        if layer.ok:
            amounts[name] = layer.values * area
    land_cover = land_cover or load_variable(BY_ID["land_cover"], ctx)
    if land_cover.ok:
        cropland = (eligibility.from_shares(land_cover.shares, [CROPLAND]) if land_cover.shares is not None
                    else eligibility.from_classes(land_cover.values, [CROPLAND]))
        amounts["cropland"] = cropland.share * area
    return amounts


def exposed(risk, amounts) -> dict[tuple[str, str], np.ndarray]:
    """(hazard, what it hurts) -> the amount in the hazard's area in each cell. A hazard with no flag (its rule is
    ignored or its layer did not load) and an amount that did not load are left out."""
    out = {}
    for hazard, names in EXPOSED.items():
        if hazard in risk.flags:
            share = np.where(np.isnan(risk.flags[hazard]), 0.0, np.nan_to_num(risk.data[hazard].values))
            out |= {(hazard, name): share * np.nan_to_num(amounts[name]) for name in names if name in amounts}
    return out


def assess(risk, amounts, can_reduce, space) -> tuple[list[dict], np.ndarray, dict[str, np.ndarray]]:
    """One row per hazard and what it hurts, with the amount in the study area and in the opportunity space; a map of
    CLASSES; and per kind of exposure a map of the most any one hazard reaches, so nothing is counted twice where
    hazards overlap. Maps are NaN outside the study area."""
    rows, most = [], {}
    reduced, other = np.zeros(space.state.shape, bool), np.zeros(space.state.shape, bool)
    for (hazard, name), amount in exposed(risk, amounts).items():
        rows.append({"hazard": hazard, "exposed": name, "can_reduce": hazard in can_reduce,
                     "study_area": float(amount.sum()), "space": float(amount[space.inside].sum())})
        most[name] = np.fmax(most.get(name, amount), amount)
        hit = (risk.flags[hazard] == 1) & (amount > 0)
        if hazard in can_reduce:
            reduced |= hit
        else:
            other |= hit
    outside = space.state == OUTSIDE_AOI
    classes = np.where(reduced, REDUCIBLE, np.where(other, RISK, NO_RISK)).astype(float)
    return rows, np.where(outside, np.nan, classes), {name: np.where(outside, np.nan, values) for name, values in most.items()}


def people_exposed(risk, amounts, can_reduce, space) -> Classified:
    """PEOPLE_EXPOSED on the grid. The log keeps near-equal counts near-equal and stops one dense town from flattening
    the rest. The scale is relative to the opportunity space: high means many people compared with the rest of it,
    not a fixed number. Cells outside the space are scaled the same way and capped at 0 and 1."""
    if "population" not in amounts:
        return Classified(PEOPLE_EXPOSED, np.full(space.state.shape, NOT_ASSESSED, np.int8),
                          reason="the population layer did not load")
    reached = [amount for (hazard, name), amount in exposed(risk, amounts).items() if name == "population" and hazard in can_reduce]
    logged = np.log1p(np.fmax.reduce(reached) if reached else np.zeros(space.state.shape))
    study = space.state != OUTSIDE_AOI
    anyone = study & (logged > 0)
    reference = logged[anyone & space.inside]
    low, high = (reference.min(), reference.max()) if reference.size else (0.0, 0.0)
    scaled = np.clip((logged - low) / (high - low), 0, 1) if high > low else np.ones(logged.shape)
    classes = np.select([~study, ~anyone, scaled <= 1 / 3, scaled <= 2 / 3], [NOT_ASSESSED, NONE, LOW, MEDIUM], HIGH)
    shares = np.stack([(classes == c).astype(float) for c in range(len(CLASS_NAMES))])
    shares[:, ~study] = np.nan
    return Classified(PEOPLE_EXPOSED, classes.astype(np.int8), shares, origin="exposure.py",
                      dataset="GHSL population x project-risk hazards x T6")
