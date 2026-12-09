"""The interactive panel: what it computes for a set of choices, and that its controls redraw it."""
import numpy as np
import pytest

from nbs_runtime import hotspots, panel, space
from nbs_runtime import opportunity as opp
from nbs_runtime.data.variables_loader import LoadContext
from nbs_runtime.grid import Grid
from nbs_runtime.panel import Choices
from nbs_runtime.suitability import NO_DATA, NOT_ELIGIBLE, SCORED, classify
from nbs_runtime.workflow import load_risk, risk_rules

GRID = Grid.from_bbox((-72.6, 18.3, -72.0, 18.8), 2000)


@pytest.fixture(scope="module")
def data():
    """What the notebook has when the panel opens, on synthetic layers."""
    rng = np.random.default_rng(2)
    ctx = LoadContext(GRID, synthetic=True, verbose=False, seed=5)
    score = rng.random(GRID.shape)
    status = rng.choice([SCORED, NOT_ELIGIBLE, NO_DATA], size=GRID.shape, p=[0.8, 0.15, 0.05])
    classes = classify(np.where(status == SCORED, score, np.nan), k=4)
    method = None                                                # no country: poverty is not assessed, as in CI
    return {"status": status, "classes": classes, "risk": load_risk(risk_rules(), ctx),
            "classified": opp.classify(opp.read_rules(method), ctx), "share": np.full(GRID.shape, 0.8)}


def view(data, choices):
    return panel.compute(choices, data["status"], data["classes"], 4, data["risk"], data["classified"], GRID, data["share"])


def test_the_choices_shape_the_space_and_the_hotspots(data):
    base = view(data, Choices((3, 4), {}, {"heat_stress_hazard": 1, "water_stress": 1}, 0.66))
    assert base.areas["space"]["km2"] > 0 and base.areas["states"][space.STATE[space.OUT_RISK]]["km2"] == 0
    assert 0 < base.hotspots["hotspot_km2"] < base.hotspots["space_km2"] == pytest.approx(base.areas["space"]["km2"])

    fewer = view(data, Choices((4,), {}, {"heat_stress_hazard": 1, "water_stress": 1}, 0.66))
    assert fewer.areas["space"]["km2"] < base.areas["space"]["km2"]                    # one class less
    excluded = view(data, Choices((3, 4), {"landslide_hazard": "exclude"}, {"heat_stress_hazard": 1}, 0.66))
    assert excluded.areas["states"][space.STATE[space.OUT_RISK]]["km2"] > 0             # a rule now takes land out
    assert excluded.areas["space"]["km2"] < base.areas["space"]["km2"]
    stricter = view(data, Choices((3, 4), {}, {"heat_stress_hazard": 1, "water_stress": 1}, 0.9))
    assert stricter.hotspots["hotspot_km2"] < base.hotspots["hotspot_km2"]              # a higher threshold
    other = view(data, Choices((3, 4), {}, {"heat_stress_hazard": 5, "water_stress": 1}, 0.66))
    assert not np.allclose(other.priority.H, base.priority.H, equal_nan=True)           # other weights


def test_without_weights_there_is_a_space_and_no_priority(data):
    nothing = view(data, Choices((3, 4), {}, {"heat_stress_hazard": 0}, 0.66))
    assert nothing.priority is None and nothing.hotspots is None and "weight" in nothing.note
    assert "give at least one variable a weight" in panel.summary_html(nothing)


def test_the_numbers_and_the_settings_to_paste(data):
    choices = Choices((4, 3), {"landslide_hazard": "exclude", "flood_hazard": "warn"},
                      {"heat_stress_hazard": 2.0, "water_stress": 0.0}, 0.7)
    html = panel.summary_html(view(data, choices))
    assert "<b>Opportunity space:</b>" in html and "<b>Hotspots:</b>" in html and "km²" in html
    assert panel.settings_text(choices, data["risk"]).splitlines() == [
        "SPACE_CLASSES = [3, 4]",
        "RISK_ACTIONS = {'landslide_hazard': 'exclude'}",          # flood is "warn" in the rules file already
        "PRIORITY_WEIGHTS = {'heat_stress_hazard': 2.0}",
        "HOTSPOT_THRESHOLD = 0.7"]


def test_moving_a_control_redraws_the_panel(data):
    pytest.importorskip("ipywidgets")
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    p = panel.Panel(data["status"], data["classes"], data["risk"], data["classified"], GRID, Choices((3, 4)),
                    share=data["share"], synthetic=True)
    assert set(p.weights) == {v for v, c in data["classified"].items() if c.assessed}   # sliders only where there is data
    assert set(p.actions) == set(data["risk"].flags) and [c for c, box in p.keep.items() if box.value] == [4, 3]
    wide = hotspots.default_weights(data["classified"], p.view.space)                  # no weights given: the defaults
    assert {v: slider.value for v, slider in p.weights.items()} == {v: wide.get(v, 0.0) for v in p.weights}
    before, space_before = p.numbers.value, p.view.areas["space"]["km2"]

    p.threshold.value = 0.95
    assert p.numbers.value != before and p.choices().threshold == 0.95
    p.keep[3].value = False
    assert p.view.areas["space"]["km2"] < space_before and "SPACE_CLASSES = [4]" in p.settings.value
    p.actions["landslide_hazard"].value = "exclude"
    assert "'landslide_hazard': 'exclude'" in p.settings.value
    for slider in p.weights.values():
        slider.value = 0
    assert p.view.priority is None and "give at least one variable a weight" in p.numbers.value
