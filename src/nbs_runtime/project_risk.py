"""Project-risk flags: the cells where a layer is outside a stated limit over enough of their area.

The rules are in config/project_risk.toml. Each factor is flagged on its own. Nothing here adds
factors together, and nothing here changes a suitability result.
"""
import tomllib
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .data.variables_loader import LoadContext, VariableData, load_variable
from .variables import BY_ID

CONFIG = Path(__file__).resolve().parents[2] / "config" / "project_risk.toml"
LIMITS = {"flag_above": "above", "flag_below": "below"}


def read_rules(path: Path | str = CONFIG) -> dict[str, dict]:
    """The rules of a config file, checked: a misspelt key or variable is an error, never ignored."""
    rules = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for variable, rule in rules.items():
        if variable not in BY_ID:
            raise ValueError(f"{variable}: not a variable of config/variables.toml")
        if set(rule) - {*LIMITS, "min_share"} or "min_share" not in rule:
            raise ValueError(f"{variable}: a rule is min_share, with flag_above or flag_below or both; got {rule}")
        if not 0 <= rule["min_share"] <= 1:
            raise ValueError(f"{variable}: min_share is a share from 0 to 1; got {rule['min_share']}")
    return rules


def flag(variable: str, rule: Mapping, ctx: LoadContext) -> tuple[VariableData, np.ndarray | None]:
    """One variable's flag on the grid: 1 flagged, 0 not flagged, NaN unknown.

    Comes with the layer it was made from, whose values are the share of each cell outside the limits.
    A rule with no limit is for a layer that is a share already, such as the share inside a protected area.
    The flag is None when the layer could not be loaded; the layer then says why.
    """
    limits = {LIMITS[key]: rule[key] for key in LIMITS if key in rule}
    share = load_variable(BY_ID[variable], ctx, **limits)
    if not share.ok:
        return share, None
    if not limits and np.nanmax(share.values, initial=0) > 1:
        raise ValueError(f"{variable}: its values are not shares from 0 to 1, so the rule needs flag_above or flag_below")
    return share, np.where(np.isnan(share.values), np.nan, share.values >= rule["min_share"])
