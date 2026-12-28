"""Any check, for each group of rows."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, with_scores


def test_group_by():
    cur, ref = frame(1500, 1), frame(1500, 2)
    cur.loc[cur["g"] == "z", "a"] += 2
    res = vm.GroupBy(vm.FeatureDrift(columns=["a", "b"]), "g").run(ds(cur), ds(ref))
    assert res.id == "FeatureDrift.by.g" and res.metrics["failed_groups"] == 1
    assert [row[1] for row in res.blocks[0]["rows"] if row[0] == "z"] == ["failed"]


def test_groups_keep_the_task_and_the_classes():
    df = with_scores()
    df.loc[df["g"] == "u", "y"] = 0  # a group where nothing ever happens
    res = vm.GroupBy(vm.ClassificationQuality(), "g").run(ds(df, features=["x"], proba="p"))
    assert [row[1] for row in res.blocks[0]["rows"]] == ["for information"] * 2
    rng = np.random.default_rng(0)
    price = pd.DataFrame({"x": range(900), "g": np.where(np.arange(900) < 60, "few", "many")})
    price["y"] = np.where(price["g"] == "few", rng.integers(1, 5, 900), rng.integers(1, 200, 900))
    by_group = vm.GroupBy(vm.RegressionQuality(), "g").run(ds(price.assign(p=0), prediction="p"))
    assert by_group.metrics["mae.few"] < 5 < by_group.metrics["mae.many"]


def test_groups_that_could_not_be_checked():
    df = frame(1000).assign(g=["A"] * 700 + ["B"] * 280 + ["C"] * 20)
    df.loc[df["g"] != "A", "a"] = np.nan
    skipped = vm.GroupBy(vm.ClassificationQuality(), "g").run(ds(df))
    assert skipped.status == "skip" and "needs a model or a prediction column" in skipped.summary
    res = vm.GroupBy(vm.MissingValues(), "g", max_groups=1).run(ds(df))
    assert res.status == "pass" and res.summary == (
        "A is fine. Not checked: B (only the largest is), C (fewer than 50 rows)."
    )
    assert res.metrics["coverage"] == pytest.approx(1 / 3) and res.metrics["rows_checked"] == 0.7
    strict = vm.GroupBy(vm.MissingValues(), "g", min_rows=1).expect("coverage", vm.eq(1))
    res = strict.run(ds(df.assign(g=df["g"].where(df.index > 4))))
    assert res.metrics["coverage"] == 1 and res.metrics["failed_groups"] == 2
    assert res.summary == "2 of 3 groups have a problem. 5 rows have no g and don't count."


def test_groups_with_nothing_to_judge_them_by():
    cur, ref = (frame(1000, seed=s).assign(p=lambda d: d["y"]) for s in (1, 2))
    check = vm.GroupBy(vm.ClassificationQuality(), "g")
    alone = check.run(ds(cur, prediction="p"))
    assert alone.status == "info" and alone.metrics["failed_groups"] is None
    without_z = ds(ref[ref["g"] != "z"], prediction="p")
    res = check.run(ds(cur, prediction="p"), without_z)
    assert res.summary == "All 2 groups are fine. Not checked: z (nothing to judge it by)."
    assert "f1.z" in res.metrics  # its numbers are there all the same


def test_a_column_that_is_not_there():
    df = frame(200)
    both = [ds(df), ds(df.drop(columns="g"))]
    for sides, where in ((both, "the reference"), (both[::-1], "the current data")):
        res = vm.GroupBy(vm.FeatureDrift(), "g").run(*sides)
        assert res.status == "error" and f"{where} has no column 'g'" in res.summary


def test_a_group_that_the_reference_never_had():
    cur, ref = frame(900, seed=1), frame(900, seed=2)
    old = ds(ref[ref["g"] != "z"], label=None)
    res = vm.GroupBy(vm.FeatureDrift().only("a"), "g").run(ds(cur, label=None), old)
    assert res.status == "pass" and res.left_out == {"z": "no rows in the reference"}


def test_a_group_that_is_no_longer_there():
    """The others are fine, and that says nothing about a shop that sends no data any more."""
    cur, ref = (frame(900, seed=s).drop(columns="y") for s in (1, 2))
    ref.loc[:9, "g"], now = "rare", vm.Dataset(cur[cur["g"] != "z"], name="April")
    by_group = vm.GroupBy(vm.FeatureDrift().only("a"), "g")
    res = by_group.run(now, vm.Dataset(ref))
    assert res.left_out == {"z": "no rows in April"}  # the rare one had only ten
    assert "Not checked: z (no rows in April)." in res.summary
    assert res.status == "pass" and res.metrics["coverage"] == 2 / 3
    assert by_group.expect("coverage", vm.eq(1)).run(now, vm.Dataset(ref)).status == "fail"
    alone = vm.GroupBy(vm.MissingValues(), "g").run(now, vm.Dataset(ref))
    assert alone.metrics["coverage"] == 1  # a check that never looks at the reference
    scored = [frame(900, seed=s).assign(p=lambda d: d["y"]) for s in (1, 2)]
    sides = ds(scored[0].query("g != 'z'"), prediction="p"), ds(scored[1], prediction="p")
    quality = vm.GroupBy(vm.ClassificationQuality(), "g").run(*sides)  # which needs none
    assert quality.left_out == {"z": "no rows in the current data"}


def test_groups_go_by_the_same_name_on_both_sides():
    """A gap turns whole numbers into 1.0 and 2.0."""
    cur, ref = (frame(900, seed=s).assign(g=np.arange(900) % 3) for s in (1, 2))
    ref.loc[0, "g"] = np.nan
    res = vm.GroupBy(vm.FeatureDrift().only("a"), "g").run(ds(cur), ds(ref))
    assert res.status == "pass" and res.metrics["coverage"] == 1
