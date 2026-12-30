"""Numbers in sentences."""

import math

import numpy as np
import pytest

from validmetrics.wording import fmt_ends, fmt_own, fmt_value


@pytest.mark.parametrize(
    "ends,spread,said",
    [
        ([1.5, 20, 34590.7], math.inf, ["1.5", "20", "34,591"]),
        ([48.80003, 48.8121, 48.8249], math.inf, ["48.80", "48.81", "48.82"]),
        ([999.5, 1000.25, 1000.75], 1, ["999.500", "1000.25", "1000.75"]),
        ([-0.00012341, -0.00012349], math.inf, ["-0.0001234", "-0.0001235"]),
        ([48.875], 100, ["48.9"]),
        ([48.875], 0.1, ["48.875"]),  # 48.9 would be the end of the city
        ([2.0, 2.0], math.inf, ["2", "2"]),
        ([], 1, []),
    ],
)
def test_the_ends_of_ranges_can_be_told_apart(ends, spread, said):
    assert fmt_ends(ends, spread) == said


def test_a_huge_number_stays_short():
    assert fmt_value(1.7976931348623157e308) == "1.8e+308" and fmt_value(1e14 + 0.5) != "1e+14"


def test_a_number_just_below_a_thousand():
    assert [fmt_value(v) for v in (999.4, 999.6, -999.6)] == ["999", "1000", "-1000"]


def test_a_value_of_your_own_can_be_looked_up():
    """A sensor stuck at 21.37 isn't at 21.4. An average has digits that nobody needs."""
    values = (21.37, -99.99, 0.125, 7.0, 29767.53, 44.98731234567, float(np.float32(21.37)), "a")
    said = ["21.37", "-99.99", "0.125", "7", "29,767.53", "45", "21.37", "a"]
    assert [fmt_own(v) for v in values] == said


def test_a_year_has_no_comma():
    """A count has one, and so does every long number."""
    said = [fmt_value(v) for v in (2024, 1977.5, 9999.4, 9999.5, 10_000, -12_345.6)]
    assert said == ["2024", "1978", "9999", "10,000", "10,000", "-12,346"]
    assert fmt_value(2024, "int") == "2,024" and fmt_ends([1977.25, 1977.5], 1) == [
        "1977.25",
        "1977.50",
    ]


def test_nearly_all_is_not_all():
    said = [fmt_value(v, "pct") for v in (0.9999, 0.9994, 0.99, 1.0, 1 - 1e-12, 1.0004, -0.9999)]
    assert said == ["99.9%", "99.9%", "99%", "100%", "100%", "100.0%", "-99.9%"]
