"""Several labels per row."""

import numpy as np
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


def test_a_gap_in_a_list_is_no_label():
    """As groupby(...).agg(list) makes them of rows without a label."""
    gaps = [["a", None], [np.nan], ["b", pd.NA], [""]] * 25
    df = pd.DataFrame({"y": gaps, "p": [["a"], [], ["b"], []] * 25})
    res = vm.MultilabelQuality("y", "p").run(df)
    assert res.metrics["f1"] == res.metrics["exact_match"] == 1
    assert {m for m in res.metrics if m.startswith("f1.")} == {"f1.a", "f1.b"}
    assert res.summary.endswith("100 lists of y hold a gap, which counts as no label.")


def test_the_same_label_as_a_number_and_as_a_text():
    df = pd.DataFrame({"y": [[1], ["1"]] * 50, "p": [["1"], [1]] * 50})
    res = vm.MultilabelQuality("y", "p").run(df)
    assert res.metrics["f1"] == 1
    assert "'y' holds both 1 and \"1\", which count as the same class" in res.summary
    assert "which count as the same class. If they are not," in res.summary


@pytest.mark.parametrize("one, other", [(1, "1"), ("1", 1), (True, "True"), (np.int64(1), "1")])
def test_a_label_that_is_written_in_another_way_in_the_predictions(one, other):
    """It is the same one, however a column is stored, but nobody should have to guess that."""
    df = pd.DataFrame({"y": [[one], ["b"]] * 50, "p": [[other], ["b"]] * 50})
    res = vm.MultilabelQuality("y", "p").run(df, df)
    assert res.metrics["f1"] == 1
    a, b = ('"' + v + '"' if isinstance(v, str) else str(v) for v in (one, other))
    assert res.summary.endswith(f"'y' holds {a} and 'p' {b}, which count as the same class.")


def test_a_whole_number_with_decimals_is_no_other_way_to_write_it():
    df = pd.DataFrame({"y": [[1], [2.0]] * 50, "p": [[1.0], [2]] * 50})
    res = vm.MultilabelQuality("y", "p").run(df)
    assert res.metrics["f1"] == 1 and "count as" not in res.summary


@pytest.mark.parametrize(
    "value, said",
    [
        ([["a"], "b"], "has ['a'] inside a list"),
        ([{"a": 1}], "has {'a': 1} inside a list"),
        (3, "should hold lists, or texts that sep= splits, not 3"),
    ],
)
def test_labels_that_cannot_be_read(value, said):
    df = pd.DataFrame({"y": pd.Series([value] * 60, dtype=object), "p": [["a"]] * 60})
    res = vm.MultilabelQuality("y", "p").run(df)
    assert res.status == "error" and f"'y' {said}" in res.summary
    fine = df.assign(y=[["a"]] * 60)
    res = vm.MultilabelQuality("y", "p").expect("f1", vm.gte(1)).run(fine, df)
    assert res.status == "pass" and f"nothing to compare with: 'y' {said}" in res.summary


def test_missing_predictions_are_counted_and_judged():
    """No other check looks at these columns, and one right answer of a hundred is no pass."""
    df = pd.DataFrame({"y": [["a"]] * 100, "p": [["a"]] + [None] * 99})
    check = vm.MultilabelQuality("y", "p").expect("f1", vm.gte(0.9))
    res = check.run(df)
    assert res.status == "warn" and "99 rows have no prediction" in res.summary
    metrics = res.metrics
    assert (metrics["prediction_coverage"], metrics["label_coverage"]) == (0.01, 1.0)
    assert (metrics["evaluated_rows"], metrics["excluded_rows"]) == (1, 99)
    assert (metrics["total_rows"], metrics["missing_predictions"]) == (100, 99)
    # Yours comes in place of the default, as always.
    assert check.expect("prediction_coverage", vm.gte(0.5)).run(df).status == "fail"
    assert vm.MultilabelQuality("y", "p").without_defaults().run(df).status == "info"
    few = df.assign(p=[["a"]] * 97 + [None] * 3, y=[["a"]] * 90 + [None] * 10)
    res = vm.MultilabelQuality("y", "p").expect("f1", vm.gte(0.9)).run(few)
    assert res.status == "pass" and res.metrics["label_coverage"] == 0.9
    assert vm.MultilabelQuality("y", "p").run(few).status == "info"  # nobody said what is good
    story = vm.Suite("Tags", [vm.MultilabelQuality("y", "p")]).run(df)._payload()["story"]
    assert "Quality" not in "".join(story)
