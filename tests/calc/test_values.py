"""Values as plain strings and numbers, whatever they are stored as."""

import numpy as np
import pandas as pd

from validmetrics.calc.values import lost_as_numbers, stored_as_numbers


def test_numbers_and_texts_in_one_column():
    parts = pd.Series([1, "1", 2.5, np.int64(3), "x", True], dtype=object)
    assert stored_as_numbers(parts).tolist() == [True, False, True, True, False, False]
    assert stored_as_numbers(pd.Series([1, 2])).all()
    assert not stored_as_numbers(pd.Series(["1", "2"])).any()


def test_what_gets_lost_when_a_text_becomes_a_number():
    kept = pd.Series(["1", " 2.50 ", "-3", "+0.5", ".5", "10", "0", "unknown", "N/A", ""])
    lost = pd.Series(["1,200", "5+", "<1", "12%", "007", "V57", "none", "-", "9" * 16, "1e5"])
    assert not lost_as_numbers(kept).any() and lost_as_numbers(lost).all()
