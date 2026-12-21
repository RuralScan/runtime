"""Future climate: the same suitability with the climate inputs of a CMIP6 scenario, for project risk.

Every climate input is CHELSA 2.1: today is its 1981-2010 average, the future its average of the same climate
models downscaled from that baseline, so the two differ only by the climate. Rainfall (bio12), annual
temperature (bio1) and the monthly temperatures of the warm season are read for the future as they are.
CHELSA has no future aridity, so the future aridity index is today's (Penman-Monteith) times the change that
rainfall over Hargreaves evapotranspiration gives between 1981-2010 and the future: the change, not the level,
comes from the simpler formula.

Today's suitability classes stay the opportunity space. A cell of the space whose future suitability falls out
of the kept classes is a project-risk warning.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .variables import BY_ID, VarSpec

CHELSA = "https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies"
# the CHELSA models downscaled for each scenario; their mean is used
MODELS = ("GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL")
SCENARIOS = ("ssp126", "ssp370", "ssp585")
PERIODS = ("2011-2040", "2041-2070", "2071-2100")


def past(variable: str) -> str:
    """A CHELSA 1981-2010 layer: a bio variable, or a monthly one with {month}."""
    if variable.startswith("bio"):
        return f"{CHELSA}/1981-2010/bio/CHELSA_{variable}_1981-2010_V.2.1.tif"
    return f"{CHELSA}/1981-2010/{variable}/CHELSA_{variable}_{{month}}_1981-2010_V.2.1.tif"


def future(variable: str, model: str, scenario: str, period: str) -> str:
    """The same layer for one model, scenario and period."""
    folder = f"{CHELSA}/{period}/{model}/{scenario}"
    if variable.startswith("bio"):
        return f"{folder}/bio/CHELSA_{variable}_{period}_{model.lower()}_{scenario}_V.2.1.tif"
    return (f"{folder}/{variable}/CHELSA_{model.lower()}_r1i1p1f1_w5e5_{scenario}_{variable}_{{month}}_"
            f"{period.replace('-', '_')}_norm.tif")


def specs(model: str, scenario: str, period: str) -> dict[str, VarSpec]:
    """The climate variables of the catalog with their future source."""
    paths = {"annual_precipitation": future("bio12", model, scenario, period),
             "mean_annual_temperature": future("bio1", model, scenario, period),
             "temperature_only_thermal_season_mean": future("tas", model, scenario, period),
             "temperature_only_thermal_day_count": future("tas", model, scenario, period)}
    out = {v: replace(BY_ID[v], path=path) for v, path in paths.items()}
    out["aridity_index"] = replace(BY_ID["aridity_index"], derive="aridity_change", params={
        **BY_ID["aridity_index"].params,
        "past": [past(v) for v in ("bio12", "tasmax", "tasmin")],
        "future": [future(v, model, scenario, period) for v in ("bio12", "tasmax", "tasmin")]})
    return out


def flag(in_space: np.ndarray, future_classes: np.ndarray, keep) -> np.ndarray:
    """1 where a cell of the opportunity space falls out of the kept classes in the future, 0 where it stays,
    NaN outside the space. `future_classes` are the future suitability's classes with today's limits."""
    return np.where(in_space, (~np.isin(future_classes, list(keep))).astype(float), np.nan)


def future_layers(today: dict[str, np.ndarray], family, ctx, scenario: str, period: str,
                  models=MODELS) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Today's layers with each climate variable of the family replaced by its mean over the models, in the
    curve's unit; and the errors by variable."""
    from . import units
    from .data.variables_loader import load_variable

    layers, errors = dict(today), {}
    by_model = [specs(m, scenario, period) for m in models]
    for v in [v for v in family.variables if v in by_model[0] and v in today]:
        loaded = [load_variable(s[v], ctx) for s in by_model]
        failed = [d.error for d in loaded if not d.ok]
        if failed:
            errors[v] = failed[0]
            continue
        layers[v] = units.convert(np.mean([d.values for d in loaded], axis=0), BY_ID[v].unit, family.recipe(v).unit)
    return layers, errors
