"""Conflicts, balance and gaps in the label."""

import numpy as np
import pandas as pd

import validmetrics as vm
from samples import ds, frame


def test_conflicting_labels():
    df = pd.DataFrame({"a": [1, 1, 2, 3], "y": ["p", "q", "p", "p"]})
    res = vm.ConflictingLabels().run(vm.Dataset(df, "y"))
    assert res.metrics["conflict_share"] == 0.5 and res.metrics["conflict_groups"] == 1
    df = frame(500)
    again = df.head(30).assign(y=df["y"].head(30).map({"yes": "no", "no": "yes"}))
    res = vm.ConflictingLabels().run(ds(pd.concat([df, again], ignore_index=True)))
    assert res.status == "fail" and res.rows.sum() == 60


def test_a_single_class_is_nothing_to_learn():
    res = vm.ClassBalance().run(ds(frame().assign(y="yes")))
    assert res.status == "warn" and res.summary == "Every label is yes."
    assert vm.ClassBalance().run(ds(frame())).status == "pass"


def test_none_of_many_equal_classes_is_rare():
    y = pd.Series([f"c{i}" for i in range(40)] * 25)
    even = pd.DataFrame({"a": np.arange(1000.0), "y": y})
    assert vm.ClassBalance().run(ds(even)).status == "pass"
    odd = vm.ClassBalance().run(ds(even[(y != "c7") | (even.a < 300)]))
    assert odd.status == "warn" and "c7" in odd.summary


def test_unlabelled_segments():
    df = frame(3000)
    rng = np.random.default_rng(0)
    even = df.assign(y=df["y"].where(rng.random(len(df)) > 0.1))
    assert vm.UnlabelledSegments().run(ds(even)).status == "pass"
    gone = df.assign(y=df["y"].where(rng.random(len(df)) > np.where(df["g"] == "z", 0.6, 0.05)))
    res = vm.UnlabelledSegments().run(ds(gone))
    assert res.status == "warn" and "g is z" in res.summary
    # The groups are measured on half of the rows, which is not all of the data.
    assert "of all rows measured." in res.summary and "overall" not in str(res.blocks)
    assert (
        f"In all rows, {res.metrics['unlabelled_share']:.1%} have no label" in res.blocks[0]["note"]
    )


def test_only_present_predictions_can_conflict():
    df = pd.DataFrame({"x": [1] * 100, "y": ["yes"] * 100, "p": ["yes"] * 50 + [None] * 50})

    def check():
        return vm.ConflictingLabels().run(vm.Dataset(df, label="y", prediction="p"))

    assert check().metrics["prediction_conflict_share"] == 0
    df.loc[0, "p"] = "no"
    assert "different predictions" in check().summary


def test_unlabelled_rows_are_not_said_to_be_spread_evenly():
    df = pd.DataFrame({"x": ["rare"] * 10 + ["common"] * 990, "y": [None] * 10 + ["a"] * 990})
    r = vm.UnlabelledSegments().run(vm.Dataset(df, label="y"))
    assert "Small groups" in r.summary


def test_rows_of_the_smallest_class():
    df = pd.DataFrame({"x": range(4), "y": list("abcd")})
    r = vm.ClassBalance().run(vm.Dataset(df, label="y"))
    assert r.metrics["smallest_count"] == 1
