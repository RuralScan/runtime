"""Project-risk flags: the cells where a layer fails a stated test over enough of their area.

The rules are in config/project_risk.toml. Each factor is flagged on its own. Nothing here adds
factors together, and nothing here changes a suitability result.
"""
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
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
        if set(rule) - {*LIMITS, "min_share"} or not set(rule) & set(LIMITS) or "min_share" not in rule:
            raise ValueError(f"{variable}: a rule is flag_above or flag_below (or both), and min_share; got {rule}")
        if not 0 <= rule["min_share"] <= 1:
            raise ValueError(f"{variable}: min_share is a share from 0 to 1; got {rule['min_share']}")
    return rules


@dataclass
class Flag:
    data: VariableData                 # where the layer came from, or why it could not be loaded
    rule: Mapping
    share: np.ndarray | None           # the share of each cell outside the limits; NaN where unknown
    flagged: np.ndarray | None         # 1 flagged, 0 not flagged, NaN unknown


def flag(variable: str, rule: Mapping, ctx: LoadContext) -> Flag:
    """One variable's flag on the grid."""
    data = load_variable(BY_ID[variable], ctx, **{LIMITS[key]: rule[key] for key in LIMITS if key in rule})
    if not data.ok:
        return Flag(data, rule, None, None)
    share = data.values
    flagged = np.where(np.isnan(share), np.nan, share >= rule["min_share"])
    return Flag(data, rule, share, flagged)
