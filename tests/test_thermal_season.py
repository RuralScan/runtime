"""The agroforestry climate rules, written as curves by the evidence repository, give its reference numbers."""
import importlib.util
import json

import numpy as np
import pytest

from conftest import requires_evidence
from nbs_runtime.data.variables_loader import thermal_season
from nbs_runtime.recipes import EVIDENCE_DIR, RECIPES_ROOT, load_family
from nbs_runtime.suitability import HARD_LIMIT, SCORED, compute
from nbs_runtime.variables import BY_ID

# Pete's six reference sites, pulled from the evidence repository with the curves (config/evidence.toml)
CHECKS = EVIDENCE_DIR / "suitability" / "overrides" / "examples" / "climate_reference_checks.json"
REFERENCES = json.loads(CHECKS.read_text(encoding="utf-8")) if CHECKS.exists() else []
MEAN, DAYS = "temperature_only_thermal_season_mean", "temperature_only_thermal_day_count"
pytestmark = requires_evidence


@pytest.mark.skipif(importlib.util.find_spec("xarray") is None, reason="the light install has no xarray")
@pytest.mark.parametrize("ref", REFERENCES, ids=[r["id"] for r in REFERENCES])
def test_the_reference_sites_give_the_reference_numbers(ref):
    mean, days = thermal_season(np.array(ref["values"]["monthly_tas"])[:, None], BY_ID[MEAN].params["threshold"])
    assert days[0] == ref["expected_thermal_days"]
    assert mean[0] == pytest.approx(ref["expected_thermal_mean"], abs=1e-12)
    fam = load_family("agroforestry", ref["candidate"].split("__")[1])
    layers = {"aridity_index": np.array([ref["values"]["ai"]]), MEAN: mean, DAYS: days}
    others = [v for v in fam.variables if v not in layers]          # the rule alone, as in the reference
    r = compute(fam, layers, eligible=np.ones(1), weights="equal", outside="evidence", drop=others)
    assert r.S[0] == pytest.approx(ref["expected_score"], abs=0.001)    # the curves are drawn within 0.001


@pytest.mark.parametrize("family", ["planted_silvoarable", "regeneration_farmland", "silvopastoral"])
def test_the_data_step_makes_the_season_the_curves_expect(family):
    for v in (MEAN, DAYS):
        curve = json.loads((RECIPES_ROOT / "agroforestry" / family / f"{v}.json").read_text(encoding="utf-8"))
        made = curve["derived_from"]
        assert (made["operator"], made["threshold"]) == ("ge", BY_ID[v].params["threshold"])
        assert made["month_lengths"] == [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        assert load_family("agroforestry", family).roles[v] == "limiting"


@pytest.mark.skipif(importlib.util.find_spec("xarray") is None, reason="the light install has no xarray")
def test_a_year_too_cold_has_no_season_and_a_missing_month_is_unknown():
    cold = np.full((12, 1), -5.0)
    gap = np.full((12, 1), 20.0)
    gap[3] = np.nan
    mean, days = thermal_season(np.concatenate([cold, gap], axis=1), 0.9)
    assert days[0] == 0 and np.isnan(mean[0])
    assert np.isnan(days[1]) and np.isnan(mean[1])


def test_too_cold_or_too_dry_is_ruled_out():
    fam = load_family("agroforestry", "regeneration_farmland")
    layers = {"aridity_index": np.array([0.5, 0.01, 0.5]), MEAN: np.array([20.0, 20.0, np.nan]),
              DAYS: np.array([365.0, 365.0, 0.0])}
    others = tuple(v for v in fam.variables if v not in layers)       # the family's other limits
    r = compute(fam, layers, eligible=np.ones(3), weights="equal", outside="evidence", drop=others)
    assert r.status.tolist() == [SCORED, HARD_LIMIT, HARD_LIMIT]      # fine, too dry, never warm
