"""An interactive panel for the guide notebook: change a choice and see the opportunity space and the
hotspots change.

The four choices are the ones the method leaves to the user: which suitability classes form the space,
what to do with each project-risk flag, how much each opportunity variable counts, and from which priority a
cell is a hotspot. Nothing is loaded again: the panel recomputes from the layers the notebook already has,
so a change takes about a second. `settings_text` gives the lines to paste in the parameters cell to keep a
choice.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import hotspots
from . import space as sp
from .grid import Grid
from .opportunity import Classified
from .project_risk import ACTIONS
from .suitability import Classes
from .variables import BY_ID
from .workflow import Risk, risk_rules


@dataclass
class Choices:
    keep: tuple[int, ...]                                   # suitability classes that form the space
    actions: dict[str, str] = field(default_factory=dict)   # risk variable -> exclude | warn | ignore
    weights: dict[str, float] = field(default_factory=dict)  # opportunity variable -> weight; empty = the defaults
    threshold: float = 0.66


@dataclass
class View:
    space: sp.Space
    priority: hotspots.Priority | None                      # None when no variable has a weight
    areas: dict[str, Any]                                   # space.areas
    hotspots: dict[str, Any] | None                         # hotspots.summary
    note: str = ""


def compute(choices: Choices, status: np.ndarray, classes: Classes, n_classes: int, risk: Risk,
            classified: Mapping[str, Classified], grid: Grid, share: np.ndarray | None = None) -> View:
    """The space, the priority and their areas for one set of choices."""
    rules = {v: {**rule, "action": choices.actions.get(v, rule["action"])} for v, rule in risk.rules.items()}
    space = sp.build(status, classes, choices.keep, n_classes, risk.flags, rules)
    areas = sp.areas(space, grid, share)
    weights = {v: w for v, w in choices.weights.items() if w > 0}
    if not weights:
        return View(space, None, areas, None, "give at least one variable a weight to see priorities")
    priority = hotspots.score(classified, space, weights)
    return View(space, priority, areas, hotspots.summary(priority, choices.threshold, space, grid, share))


def settings_text(choices: Choices, risk: Risk) -> str:
    """The lines of the parameters cell that give these choices again."""
    in_file = risk_rules()
    changed = {v: a for v, a in choices.actions.items() if in_file.get(v, {}).get("action") != a}
    weights = {v: w for v, w in choices.weights.items() if w > 0}
    return "\n".join([f"SPACE_CLASSES = {sorted(choices.keep)}", f"RISK_ACTIONS = {changed}",
                      f"PRIORITY_WEIGHTS = {weights}", f"HOTSPOT_THRESHOLD = {choices.threshold:g}"])


def summary_html(view: View) -> str:
    """The numbers under the controls."""
    a = view.areas
    by_state = {name: values["km2"] for name, values in a["states"].items()}
    unknown = by_state[sp.STATE[sp.UNKNOWN_SUITABILITY]] + by_state[sp.STATE[sp.UNKNOWN_RISK]]
    lines = [(f"<b>Opportunity space:</b> {a['space']['km2']:,.0f} km² in {a['space']['cells']:,} cells "
              f"(eligible land: {a['space']['eligible_km2']:,.0f} km²) · excluded by a risk rule: "
              f"{by_state[sp.STATE[sp.OUT_RISK]]:,.0f} km² · unknown: {unknown:,.0f} km²")]
    h = view.hotspots
    if h is None:
        lines.append(f"<b>Hotspots:</b> {view.note}")
    else:
        lines.append(f"<b>Hotspots:</b> {h['hotspot_km2']:,.0f} km² ({h['hotspot_share_of_space'] or 0:.0%} of the space; "
                     f"eligible land: {h['hotspot_eligible_km2']:,.0f} km²) · priority unknown: {h['unknown_km2']:,.0f} km²"
                     + (f" · average priority: {h['mean_priority']:.2f}" if h["mean_priority"] is not None else ""))
    return "<br>".join(lines)


class Panel:
    """The controls, the maps and the numbers. `box` is the widget to display."""

    def __init__(self, status: np.ndarray, classes: Classes, risk: Risk, classified: Mapping[str, Classified],
                 grid: Grid, choices: Choices, n_classes: int | None = None, share: np.ndarray | None = None,
                 boundary=None, synthetic: bool = False):
        import ipywidgets as w

        self.data = (status, classes, n_classes or classes.k, risk, classified, grid, share)
        self.boundary, self.synthetic, self.risk, self.grid = boundary, synthetic, risk, grid
        self.labels = {v: c.rule.label for v, c in classified.items()}
        wide = {"description_width": "initial"}
        kept = sp.kept_classes(choices.keep, n_classes or classes.k, classes.k)
        self.keep = {c: w.Checkbox(value=c in kept, description=sp.class_name(c, classes.k), indent=False,
                                   layout=w.Layout(width="130px")) for c in range(classes.k, 0, -1)}
        self.actions = {v: w.Dropdown(options=list(ACTIONS), value=choices.actions.get(v, rule["action"]),
                                      description=v.replace("_", " "), tooltip=BY_ID[v].label, style=wide,
                                      layout=w.Layout(width="330px"))
                        for v, rule in risk.rules.items() if v in risk.flags}
        assessed = [v for v, c in classified.items() if c.assessed]
        start = choices.weights or hotspots.default_weights(
            classified, sp.build(status, classes, choices.keep, n_classes or classes.k, risk.flags, risk.rules))
        start = {v: float(start.get(v, 0)) for v in assessed}
        self.weights = {v: w.FloatSlider(value=start[v], min=0, max=5, step=0.5, readout_format=".1f", style=wide,
                                         description=self.labels[v], continuous_update=False,
                                         layout=w.Layout(width="330px")) for v in assessed}
        self.threshold = w.FloatSlider(value=choices.threshold, min=0.05, max=1.0, step=0.01, readout_format=".2f",
                                       description="A hotspot has a priority of at least", style=wide,
                                       continuous_update=False, layout=w.Layout(width="520px"))
        self.numbers, self.settings, self.maps = w.HTML(), w.HTML(), w.Output()
        waiting = [c.rule.label for c in classified.values() if not c.assessed]
        self.box = w.VBox([
            w.HTML("<b>1. Suitability classes that form the opportunity space</b>"),
            w.HBox(list(self.keep.values())),
            w.HTML("<b>2. What to do with each project-risk flag</b> "
                   "(exclude: the cell leaves the space · warn: it stays, with the flag · ignore)"),
            w.GridBox(list(self.actions.values()), layout=w.Layout(grid_template_columns="repeat(3, 340px)")),
            w.HTML("<b>3. How much each opportunity variable counts</b> (0 = not used)"
                   + (f"<br><i>No data yet, so no weight: {', '.join(waiting)}</i>" if waiting else "")),
            w.GridBox(list(self.weights.values()), layout=w.Layout(grid_template_columns="repeat(3, 340px)")),
            w.HTML("<b>4. From which priority a cell is a hotspot</b> (0 = every variable none, 1 = every variable high)"),
            self.threshold, self.numbers, self.maps, self.settings])
        for control in (*self.keep.values(), *self.actions.values(), *self.weights.values(), self.threshold):
            control.observe(self.refresh, names="value")
        self.refresh()

    def choices(self) -> Choices:
        return Choices(tuple(c for c, box in self.keep.items() if box.value),
                       {v: menu.value for v, menu in self.actions.items()},
                       {v: float(slider.value) for v, slider in self.weights.items()}, float(self.threshold.value))

    def refresh(self, _change=None) -> None:
        import matplotlib.pyplot as plt
        from IPython.display import clear_output, display

        from . import viz

        choices = self.choices()
        self.view = compute(choices, *self.data)
        self.numbers.value = summary_html(self.view)
        self.settings.value = ("To keep these choices, paste them in the parameters cell (1.1) and run the notebook again:"
                               f"<pre>{settings_text(choices, self.risk)}</pre>")
        with self.maps:
            clear_output(wait=True)
            if self.view.priority is None:
                figure = viz.plot_space(self.view.space, self.grid, self.synthetic, None, self.boundary)
            else:
                figure = viz.plot_priority(self.view.space, self.view.priority, choices.threshold, self.grid, self.labels,
                                           self.synthetic, None, self.boundary)
            display(figure)
            plt.close(figure)
