"""What stands for a gap, and what may have a meaning of its own."""

import numpy as np
import pandas as pd
import pytest

from validmetrics.calc.placeholders import (
    can_be_a_gap,
    can_be_a_name,
    codes,
    is_a_gap,
    named_by_signs,
    only_punctuation,
    says_no_number,
)


def test_words_for_a_gap():
    said = pd.Series(["N/A", " ? ", "NULL", "-", "none", "NA", "no", "0", "Nantes"])
    assert can_be_a_gap(said).tolist() == [True] * 6 + [False] * 3
    assert is_a_gap(said).tolist() == [True] * 3 + [False] * 6
    assert can_be_a_name(said).tolist() == [False] * 4 + [True] * 2 + [False] * 3
    own = frozenset({"no", "none"})
    assert can_be_a_gap(said, own)[6] and is_a_gap(said, own)[[4, 6]].all()


def test_words_where_a_number_should_be():
    said = pd.Series(["unknown", "NA", "", "none", "-", "free", "12"])
    assert says_no_number(said).tolist() == [True] * 3 + [False] * 4


@pytest.mark.parametrize("names", [("+", "-"), ("-", "pos"), ("$", "$$", "$$$"), ("+", "-", "?")])
def test_categories_that_are_called_by_signs(names):
    assert named_by_signs(pd.Series(names)) and not can_be_a_gap(pd.Series(names))[:2].any()


@pytest.mark.parametrize("names", [("-",), ("-", "yes", "no"), ("-", "###", "ok", "fine")])
def test_signs_among_words(names):
    assert not named_by_signs(pd.Series(names))


def test_an_emoji_says_something():
    said = pd.Series(["###", "...", ":)", "👍", "❤️", "+", "€", "♀", "a!", ""], index=[7] * 10)
    assert only_punctuation(said).tolist() == [True] * 3 + [False] * 6 + [True]


@pytest.mark.parametrize(
    "others,code,sure",
    [
        (range(10, 5000), -9, True),
        (range(18, 90), -999, True),
        (range(18, 90), 999, False),  # would be the price of something elsewhere
        (range(0, 50), -1, False),  # comes right after 0
        (range(-40, 40), -999, True),
        ([*range(-20, 20), -300, 300], -999, False),  # not that far away
        ([*range(5, 90), 999], -999, False),  # sold for that and taken back
    ],
)
def test_numbers_for_a_gap(others, code, sure):
    assert codes(np.r_[others, [code] * 3].astype(float)) == {code: sure}
    assert codes(np.r_[others, [code] * 2].astype(float)) == {}
