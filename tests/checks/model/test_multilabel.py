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


def test_a_label_without_a_row_has_no_recall():
    old = pd.DataFrame({"y": [["a", "b"], ["c"]] * 50, "p": [["a", "b"], ["c"]] * 50})
    now = pd.DataFrame({"y": [["a"], ["a"]] * 50, "p": [["a", "b"], ["a"]] * 50})
    check = vm.MultilabelQuality("y", "p").without_defaults()
    for label in "bc":  # one was only predicted, and the other isn't there at all
        check.expect(f"recall.{label}", vm.gte(0.5))
    res = check.run(now, old)
    assert res.metrics["recall.b"] is None and res.metrics["precision.b"] == 0
    assert res.status == "warn" and [c.status for c in res.conditions] == ["skip", "skip"]
    assert [i["label"] for i in res.blocks[1]["items"]] == ["a"]
    unknown = vm.MultilabelQuality("y", "p").expect("recall.d", vm.gte(0.5)).run(now, old)
    assert unknown.status == "error" and "No metric named 'recall.d'" in unknown.summary


def test_numbers_as_labels():
    df = pd.DataFrame({"y": [[1, 2], [3]] * 50, "p": [[1.0, 2.0], [3.0]] * 50})
    assert vm.MultilabelQuality("y", "p").run(df).metrics["f1"] == 1


def test_the_same_column_twice():
    with pytest.raises(ValueError, match="different columns"):
        vm.MultilabelQuality("y", "y")


def test_a_reference_that_cannot_be_used_hides_nothing():
    now = pd.DataFrame({"y": [["a"]] * 100, "p": [["b"]] * 100})
    check = vm.MultilabelQuality("y", "p").expect("f1", vm.gte(0.9))
    why = "The reference has nothing to compare with: no rows have both a label and a prediction."
    assert check.run(now).status == "fail"
    res = check.run(now, now.assign(p=None))
    assert res.status == "fail" and why in res.summary
    assert check.run(now, now[["y"]]).status == "fail"  # training data without predictions
    relative = vm.MultilabelQuality("y", "p").expect("f1", vm.no_worse_than_reference(0.1))
    res = relative.run(now, now.assign(p=None))
    assert res.status == "warn" and "the reference has no value for it" in res.summary
