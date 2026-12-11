"""Units of a curve and of the data it is scored on.

The curves come from the evidence repository and keep the unit the papers used (slope in percent, soil carbon
in percent). The data keeps the unit of its dataset (config/variables.toml: slope in degrees, carbon in g/kg).
Before a value is scored it is converted to the curve's unit, exactly, and only through a conversion listed
here. A pair of units with no conversion blocks the run: a slope curve in percent read on degrees would be
silently wrong.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

ALIASES = {
    "mm/yr": "mm/year", "mm year-1": "mm/year", "mm per year": "mm/year",
    "deg": "degrees", "degree": "degrees", "°": "degrees",
    "metres": "m", "meters": "m",
    "dimensionless": "unitless", "-": "unitless", "": "unitless", "index": "unitless",
    "°c": "degc", "celsius": "degc",
    "ph units": "ph",
    "%": "percent",
    "kg/dm3": "g/cm3",
}


def norm(unit: str) -> str:
    u = unit.strip().lower()
    return ALIASES.get(u, u)


def same(a: str, b: str) -> bool:
    """Whether two spellings name the same unit."""
    return norm(a) == norm(b)


# (unit of the data, unit of the curve) -> (data to curve, what it does). Keys are normalised spellings.
CONVERSIONS: dict[tuple[str, str], tuple[Callable[[np.ndarray], np.ndarray], str]] = {
    ("degrees", "percent"): (lambda v: np.tan(np.radians(v)) * 100.0, "slope: percent = tan(degrees) x 100"),
    ("percent", "degrees"): (lambda v: np.degrees(np.arctan(v / 100.0)), "slope: degrees = atan(percent / 100)"),
    ("g/kg", "percent"): (lambda v: v / 10.0, "mass fraction: percent = g/kg / 10"),
    ("unitless", "index x 10000"): (lambda v: v * 10_000.0, "aridity index stored x 10,000"),
    ("mm/year", "mm"): (lambda v: v, "the curve's mm is an annual total"),
}


def _identity(v):
    return v


def converter(data_unit: str, curve_unit: str) -> Callable[[np.ndarray], np.ndarray] | None:
    """The function that takes data in `data_unit` to `curve_unit`; None if there is no exact conversion."""
    if same(data_unit, curve_unit):
        return _identity
    hit = CONVERSIONS.get((norm(data_unit), norm(curve_unit)))
    return hit[0] if hit else None


def describe(data_unit: str, curve_unit: str) -> str:
    """One line for plans and manifests."""
    if same(data_unit, curve_unit):
        return f"{curve_unit} (no conversion)"
    hit = CONVERSIONS.get((norm(data_unit), norm(curve_unit)))
    return f"{data_unit} -> {curve_unit} ({hit[1]})" if hit else f"{data_unit} -> {curve_unit}: NO CONVERSION"


def convert(values, data_unit: str, curve_unit: str) -> np.ndarray:
    f = converter(data_unit, curve_unit)
    if f is None:
        raise ValueError(f"no conversion from {data_unit!r} to {curve_unit!r}; add one to units.CONVERSIONS")
    return f(np.asarray(values, dtype=float))
