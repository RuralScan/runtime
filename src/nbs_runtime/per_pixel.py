"""Limits and curves applied to a layer's own pixels, before they are averaged to the grid.

Averaging first hides what is inside a cell: one tenth of a cell under 2 m of water averages to 0.2 m.

    above, below   limits: the cell holds the share of it outside them
    curve          {"x": [...], "score": [...]}: the cell holds its mean score. With limits as well,
                   the pixels outside them are left out of the mean.
"""
from collections.abc import Mapping

import numpy as np


def on_array(values: np.ndarray, above: float | None = None, below: float | None = None,
             curve: Mapping | None = None) -> np.ndarray:
    outside = np.zeros(values.shape, dtype=bool)
    if above is not None:
        outside |= values > above
    if below is not None:
        outside |= values < below
    if curve is None:
        return np.where(np.isnan(values), np.nan, outside)
    return np.where(outside, np.nan, np.interp(values, curve["x"], curve["score"]))


def on_image(image, above: float | None = None, below: float | None = None, curve: Mapping | None = None):
    outside = image.multiply(0)
    if above is not None:
        outside = outside.Or(image.gt(above))
    if below is not None:
        outside = outside.Or(image.lt(below))
    if curve is None:
        return outside
    return image.interpolate(list(curve["x"]), list(curve["score"]), "clamp").updateMask(outside.Not())


def name(above: float | None = None, below: float | None = None, curve: Mapping | None = None) -> str:
    """Keeps the cached results of different settings apart."""
    parts = [f"{label}_{value:g}" for label, value in (("above", above), ("below", below)) if value is not None]
    if curve is not None:
        parts.append("curve_" + "_".join(f"{x:g}-{score:g}" for x, score in zip(curve["x"], curve["score"], strict=True)))
    return "_".join(parts)
