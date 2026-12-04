"""Project-risk flags from the rules in config/project_risk.toml. Each factor is flagged on its own."""
import tomllib
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .data.variables_loader import LoadContext, VariableData, load_variable
from .variables import BY_ID

CONFIG = Path(__file__).resolve().parents[2] / "config" / "project_risk.toml"


def read_rules(path: Path | str = CONFIG) -> dict[str, dict]:
    rules = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for variable, rule in rules.items():
        if variable not in BY_ID:
            raise ValueError(f"{variable}: not a variable of config/variables.toml")
        if set(rule) - {"above", "below", "min_share"} or "min_share" not in rule:
            raise ValueError(f"{variable}: a rule is min_share, with above or below or both; got {rule}")
        if not 0 <= rule["min_share"] <= 1:
            raise ValueError(f"{variable}: min_share is a share from 0 to 1; got {rule['min_share']}")
    return rules


def flag(variable: str, rule: Mapping, ctx: LoadContext) -> tuple[VariableData, np.ndarray | None]:
    """The layer and its flag: 1 flagged, 0 not, NaN unknown. The flag is None if the layer failed to load."""
    share = load_variable(BY_ID[variable], ctx, above=rule.get("above"), below=rule.get("below"))
    if not share.ok:
        return share, None
    if "above" not in rule and "below" not in rule and np.nanmax(share.values, initial=0) > 1:
        raise ValueError(f"{variable}: its values are not shares from 0 to 1, so the rule needs above or below")
    return share, np.where(np.isnan(share.values), np.nan, share.values >= rule["min_share"])
