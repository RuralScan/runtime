import numpy as np
import pytest

from nbs_runtime import units


def test_same_unit_spellings():
    assert units.same("pH", "pH units") and units.same("dimensionless", "unitless") and units.same("°", "degrees")
    assert not units.same("mm", "mm/year")


def test_exact_conversions_from_the_data_unit_to_the_curve_unit():
    assert units.convert(np.array([45.0]), "degrees", "percent")[0] == pytest.approx(100.0)
    assert units.convert(np.array([12.0]), "g/kg", "percent")[0] == pytest.approx(1.2)
    assert units.convert(np.array([0.65]), "dimensionless", "index x 10000")[0] == pytest.approx(6500.0)
    assert units.convert(np.array([1200.0]), "mm/year", "mm")[0] == 1200.0
    assert units.converter("pH units", "pH") is not None


def test_no_conversion_is_an_error_not_a_guess():
    assert units.converter("degrees", "radians") is None
    assert "NO CONVERSION" in units.describe("mm/day", "mm")
    with pytest.raises(ValueError, match="no conversion"):
        units.convert([1.0], "mm/day", "mm")
