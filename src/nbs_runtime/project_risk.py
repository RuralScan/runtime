"""Project-risk flags from the rules in config/project_risk.toml. Each factor is flagged on its own.

The rules are the same for every practice. T3 in the evidence repository says how much each hazard threatens the
practice itself, so a flag can be read for the practice; it does not change the rules or their actions.
"""
import csv
import tomllib
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .data.variables_loader import LoadContext, VariableData, load_variable
from .recipes import EVIDENCE_DIR
from .variables import BY_ID

CONFIG = Path(__file__).resolve().parents[2] / "config" / "project_risk.toml"
ACTIONS = ("exclude", "warn", "ignore")
THREATS = EVIDENCE_DIR / "runtime_inputs" / "t3" / "threats.csv"


def read_rules(path: Path | str = CONFIG) -> dict[str, dict]:
    rules = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for variable, rule in rules.items():
        if variable not in BY_ID:
            raise ValueError(f"{variable}: not a variable of config/variables.toml")
        if set(rule) - {"above", "below", "min_share", "action"} or not {"min_share", "action"} <= set(rule):
            raise ValueError(f"{variable}: a rule is action and min_share, with above or below or both; got {rule}")
        if rule["action"] not in ACTIONS:
            raise ValueError(f"{variable}: action is one of {', '.join(ACTIONS)}; got {rule['action']!r}")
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


def excluded(flags: Mapping[str, np.ndarray], rules: Mapping[str, Mapping]) -> np.ndarray:
    """1 where a flag whose rule says "exclude" is raised, 0 where none is, NaN where that is unknown."""
    shape = next(iter(flags.values())).shape
    stack = np.stack([flags[v] for v in flags if rules[v]["action"] == "exclude"] or [np.zeros(shape)])
    return np.where((stack == 1).any(axis=0), 1.0, np.where(np.isnan(stack).any(axis=0), np.nan, 0.0))


def practice_rows(path: Path | str, key: str, nbs: str, family: str) -> dict[str, dict]:
    """`key` -> the row of an evidence table (T3, T6) for this practice: the family's own row where there is one,
    else the practice's."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["nbs_id"] == nbs]
    shared = {row[key]: row for row in rows if not row["family"]}
    own = {row[key]: row for row in rows if row["family"].endswith(f"__{family}")}
    return {**shared, **own}


def threats(nbs: str, family: str, path: Path | str = THREATS) -> dict[str, dict]:
    """hazard -> the T3 row for this practice."""
    return practice_rows(path, "hazard", nbs, family)
