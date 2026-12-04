"""A calculation applied to a layer's own pixels before they are averaged to the grid.

Averaging first hides what is inside a cell: a cell that is one tenth floodplain under 2 m of water
averages to 0.2 m and passes a 0.5 m test. Applied to the pixels first, the same test says a tenth of
the cell floods. So limits and curves run on the data as it is stored, and the grid holds their average.

Three settings, in the variable's unit, used alone or together:

    above=35                a limit: pixels over 35 are outside it
    below=100               a limit: pixels under 100 are outside it
    curve={"x": [...], "score": [...]}
                            the score read off a curve, flat beyond its ends. An evidence curve file
                            fits here as it is.

With limits only, the cell holds the share of it that is outside them, from 0 to 1.
With a curve, the cell holds its mean score. Add limits and the pixels outside them are left out of
that mean: the land is ruled out first and what is left is scored. Ask for the share ruled out with
the same limits and no curve.

Unknown stays unknown throughout.
"""
from collections.abc import Mapping

import numpy as np


def on_array(values: np.ndarray, above: float | None = None, below: float | None = None,
             curve: Mapping | None = None) -> np.ndarray:
    """The calculation over a numpy array."""
    outside = np.zeros(values.shape, dtype=bool)
    if above is not None:
        outside |= values > above
    if below is not None:
        outside |= values < below
    if curve is None:
        return np.where(np.isnan(values), np.nan, outside)
    return np.where(outside, np.nan, np.interp(values, curve["x"], curve["score"]))        # NaN in, NaN out


def on_image(image, above: float | None = None, below: float | None = None, curve: Mapping | None = None):
    """The calculation over an Earth Engine image. Masked pixels stay masked."""
    outside = image.multiply(0)
    if above is not None:
        outside = outside.Or(image.gt(above))
    if below is not None:
        outside = outside.Or(image.lt(below))
    if curve is None:
        return outside
    return image.interpolate(list(curve["x"]), list(curve["score"]), "clamp").updateMask(outside.Not())


def name(above: float | None = None, below: float | None = None, curve: Mapping | None = None) -> str:
    """A short name for the settings, used to keep their results apart in the cache."""
    parts = [f"{label}_{value:g}" for label, value in (("above", above), ("below", below)) if value is not None]
    if curve is not None:
        parts.append("curve_" + "_".join(f"{x:g}-{score:g}" for x, score in zip(curve["x"], curve["score"], strict=True)))
    return "_".join(parts)
