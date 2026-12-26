"""Several labels per row."""

import pandas as pd
import pytest

import validmetrics as vm


def test_multilabel_quality():
    df = pd.DataFrame({"y": [["a", "b"], ["b"], []], "p": [["a"], ["b", "c"], []]})
    m = vm.MultilabelQuality("y", "p").run(vm.Dataset(df)).metrics
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["exact_match"] == pytest.approx(1 / 3)
    assert m["wrong_share"] == pytest.approx(2 / 9)
    text = vm.Dataset(pd.DataFrame({"y": ["a, b", "b"], "p": ["a", "b"]}))
    m = vm.MultilabelQuality("y", "p", sep=",").run(text).metrics
    assert m["recall"] == pytest.approx(2 / 3)
