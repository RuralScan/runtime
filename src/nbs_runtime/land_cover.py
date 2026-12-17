"""Which ESA WorldCover classes a family can be implemented on, from the papers' land-cover terms.

The evidence ships each family's terms in the papers' own words: ``land_cover.json`` next to its curves, with
``included`` and ``excluded`` terms. What a term means in WorldCover is decided here, in
``config/land_cover_terms.toml``, so the evidence stays free of any dataset. The eligible classes are those of the
included terms minus those of the excluded ones: a class an excluded term names is never eligible.
"""
from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .recipes import RECIPES_ROOT, REPO_ROOT

TERMS_FILE = "land_cover.json"
TERMS_PATH = REPO_ROOT / "config" / "land_cover_terms.toml"


@dataclass(frozen=True)
class EvidenceClasses:
    classes: tuple[int, ...]          # the eligible WorldCover classes
    no_class: tuple[str, ...]         # terms that name no WorldCover class ([] in the table)
    unknown: tuple[str, ...]          # terms missing from the table
    path: Path


def from_evidence(nbs: str, family: str, root: Path | str = RECIPES_ROOT,
                  terms_path: Path | str = TERMS_PATH) -> EvidenceClasses | None:
    """The family's eligible classes from its land-cover terms; None when the evidence has none."""
    path = Path(root) / nbs / family / TERMS_FILE
    if not path.is_file():
        return None
    terms = json.loads(path.read_text(encoding="utf-8"))
    table = tomllib.loads(Path(terms_path).read_text(encoding="utf-8"))["terms"]
    included = {c for t in terms["included"] for c in table.get(t, [])}
    excluded = {c for t in terms["excluded"] for c in table.get(t, [])}
    named = terms["included"] + terms["excluded"]
    return EvidenceClasses(tuple(sorted(included - excluded)),
                           tuple(t for t in named if table.get(t) == []),
                           tuple(t for t in named if t not in table), path)
