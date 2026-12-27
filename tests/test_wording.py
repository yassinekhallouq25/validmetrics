"""Numbers in sentences."""

import math

import pytest

from validmetrics.wording import fmt_ends, fmt_value


@pytest.mark.parametrize(
    "ends,spread,said",
    [
        ([1.5, 20, 34590.7], math.inf, ["1.5", "20", "34,591"]),
        ([48.80003, 48.8121, 48.8249], math.inf, ["48.80", "48.81", "48.82"]),
        ([999.5, 1000.25, 1000.75], 1, ["999.500", "1,000.25", "1,000.75"]),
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
