"""Whether a model does as well for one group as for another."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import BAD, ds, frame


def test_group_fairness():
    df = frame(3000)
    rng = np.random.default_rng(0)
    df["p"] = np.where(rng.random(3000) < 0.15, np.where(df["y"] == "yes", "no", "yes"), df["y"])
    assert vm.GroupFairness("g").run(ds(df, prediction="p")).status == "pass"
    worse = (df["g"] == "z") & (rng.random(3000) < 0.3)
    df.loc[worse, "p"] = np.where(df.loc[worse, "y"] == "yes", "no", "yes")
    res = vm.GroupFairness("g").run(ds(df, prediction="p"))
    assert res.status in BAD and "weakest for z" in res.summary
    by_two = vm.GroupFairness("g", control="a", max_groups=3).run(ds(df, prediction="p"))
    assert by_two.blocks[0]["type"] == "matrix"


def test_groups_are_only_compared_at_the_same_level():
    df = pd.DataFrame({"a": range(400), "y": [0, 1] * 200, "g": ["A"] * 200 + ["B"] * 200})
    df["p"], df["shop"] = np.where(df["g"] == "A", df["y"], 1 - df["y"]), df["g"].str.lower()
    apart = vm.GroupFairness("g", control="shop").run(ds(df, prediction="p"))
    assert apart.status == "skip" and "Needs two groups at the same level of shop" in apart.summary
    df["shop"] = np.where(df.index % 4 == 0, "both", df["shop"])
    res = vm.GroupFairness("g", control="shop").run(ds(df, prediction="p"))
    assert res.status == "fail" and res.metrics["worst_gap"] == 0.5
    assert res.left_out == dict.fromkeys(("A in a", "B in b"), "no other group to compare it with")


def test_a_small_group_counts_for_the_average():
    """It has too few rows to be judged by itself, and they still move what the others are
    compared with."""

    def run(small, **kw):
        right = np.arange(800 + small) >= 88  # 22% of the first group are wrong
        right[800:] = False
        df = pd.DataFrame({"a": range(len(right)), "y": np.resize([0, 1], len(right))})
        df["g"], df["p"] = ["A"] * 400 + ["B"] * 400 + ["C"] * small, np.where(right, df["y"], 2)
        return vm.GroupFairness("g", **kw).run(ds(df.assign(s=df["g"] == "C"), prediction="p"))

    alone, three = run(0), run(29)
    assert (alone.status, three.status) == ("warn", "pass")
    rows = [three.metrics[k] for k in ("evaluated_rows", "excluded_rows", "compared_rows")]
    assert rows == [829, 0, 800] and three.left_out == {"C": "fewer than 30 rows"}
    apart = run(29, control="s")  # at a level of its own, it counts for nothing
    assert apart.status == "warn" and apart.metrics["evaluated_rows"] == 800


def without(lost, *rows, **kw):
    """Three groups with the same quality. The last one lacks ``lost``, apart from these rows."""
    df = pd.DataFrame({"a": range(200), "g": ["A"] * 60 + ["B"] * 60 + ["C"] * 80})
    df = df.assign(age=df["a"] / 4 + 18, y=["no", "yes"] * 100, p=["no", "yes"] * 100)
    df = df.astype({"y": object, "p": object})
    df[lost] = df[lost].where((df["g"] != "C") | df["a"].isin(rows))
    return vm.GroupFairness(**{"column": "g", **kw}).run(ds(df, prediction="p"))


def test_a_group_that_nobody_can_judge_is_named():
    """What the model did for A and B says nothing about C."""
    whys = {
        ("p", 120): "no predictions",
        ("p", 149): "fewer than 30 predictions",
        ("y", 120): "no labels",
        ("y", 149): "fewer than 30 labels",
    }
    for (lost, end), why in whys.items():
        res = without(lost, *range(120, end))
        assert res.left_out == {"C": why} and f"Not checked: C ({why})." in res.summary
        assert res.metrics["coverage"] == 2 / 3 and res.metrics["compared_rows"] == 120
    res = without("p", *range(120, 200, 2))  # every second row, which is enough of them
    assert not res.left_out and res.blocks[1]["columns"][-1] == ["Rows with a prediction", "pct"]
    assert {row[0]: row[-1] for row in res.blocks[1]["rows"]} == {"A": 1, "B": 1, "C": 0.5}
    alone = without("p", control="g")
    assert alone.status == "skip" and "30 rows each that have a label and a pred" in alone.summary


def test_numbers_that_nobody_can_judge_are_a_group_too():
    ages = dict(column="age", max_groups=4, min_rows=20)
    assert without("p", **ages).left_out == {"55.3 to 67.8": "no predictions"}
    # Those with a label decide where the groups end, because these can be judged.
    assert without("y", **ages).left_out == {"above 47.8": "no labels"}
    assert without("y", *range(120, 185), **ages).left_out == {}  # too few to be missed


def test_a_gap_in_selection_is_told_and_not_judged():
    """Each group can be predicted equally well, and still get very different answers."""
    df = pd.DataFrame({"a": range(400), "g": ["A"] * 200 + ["B"] * 200, "y": [0] * 200 + [1] * 200})
    data = ds(df.assign(p=df["y"]), prediction="p")
    res = vm.GroupFairness("g").run(data)
    assert res.status == "pass" and res.metrics["selection_gap"] == 1
    assert res.summary == (
        "Accuracy is the same for every group, 100%. 1 is predicted for 100% of B and 0% of A. To "
        "judge that too, set a limit on selection_gap."
    )
    strict = vm.GroupFairness("g").expect("selection_gap", vm.lte(0.2)).run(data)
    assert strict.status == "fail" and "To judge" not in strict.summary


def test_equal_groups_at_levels_that_differ():
    """Both groups are always right at one level, and always wrong at the other."""
    n = 400
    df = pd.DataFrame({"g": ["A", "B"] * (n // 2), "shop": ["One"] * 200 + ["Two"] * 200})
    df["y"] = ["a", "a", "b", "b"] * (n // 4)
    other = df["y"].map({"a": "b", "b": "a"})

    def summary(right, **kw):
        data = ds(df.assign(p=df["y"].where(right, other)), prediction="p")
        res = vm.GroupFairness("g", **kw).run(data)
        assert bool(res.features) == ("weakest" in res.summary)  # what the page of g says
        return res.summary

    first = df["shop"] == "One"
    assert summary(first, control="shop") == (
        "At each level of shop, accuracy is the same for every group. It differs between the "
        "levels: 0% where shop is Two and 100% where shop is One."
    )
    assert summary(first | True, control="shop") == "Accuracy is the same for every group, 100%."
    assert summary(first).startswith("Accuracy is the same for every group, 50%.")
    # A group is weakest among those next to it, and not in all of the data.
    worse = summary(first & ((df["g"] == "A") | (df.index % 4 == 1)), control="shop")
    assert worse.startswith("Where shop is One, accuracy is weakest for B, at 50%.")


@pytest.mark.parametrize("unit", [1, 1e-12, 1e12])
def test_levels_with_errors_of_another_size(unit):
    """In each shop, both groups are off by the same. In the second one that is twice as much."""
    df = pd.DataFrame({"g": ["A", "B"] * 100, "shop": ["One"] * 100 + ["Two"] * 100, "y": 0.0})
    df["p"] = df["shop"].map({"One": unit, "Two": 2 * unit})
    data = ds(df, prediction="p", task="regression")
    res = vm.GroupFairness("g", control="shop").run(data)
    assert res.status == "pass" and "It differs between the levels: " in res.summary
    alone = vm.GroupFairness("g").run(data)
    assert alone.summary.startswith("Mean absolute error is the same for every group, ")


def found_by_group(**groups):
    """The model has the same accuracy in each group. ``groups``: (positive rows, found ones)"""
    parts = []
    for name, (rows, found) in groups.items():
        y, p = np.zeros(400, dtype=int), np.zeros(400, dtype=int)
        y[:rows], p[:found] = 1, 1
        p[rows : rows + 40 - (rows - found)] = 1  # 40 mistakes in every group
        parts.append(pd.DataFrame({"g": name, "y": y, "p": p}))
    df = pd.concat(parts, ignore_index=True)
    return ds(df.assign(a=range(len(df))), prediction="p")


def test_equal_accuracy_can_hide_a_gap_in_recall():
    data = found_by_group(A=(40, 40), B=(40, 0))
    res = vm.GroupFairness("g").run(data)
    assert res.metrics["worst_gap"] == 0 and res.metrics["confirmed_recall_gap"] == 1
    assert res.status == "warn" and "Recall of 1 is 100% for A and 0% for B." in res.summary
    assert "Recall of 1 differs between groups" in str(res.features["g"])
    # Your own limit on the gap takes the place of this one.
    assert vm.GroupFairness("g").expect("recall_gap", vm.lte(1)).run(data).status == "pass"
    assert vm.GroupFairness("g").expect("recall_gap", vm.lte(0.5)).run(data).status == "fail"


def test_a_gap_in_recall_has_to_be_large_and_no_chance():
    few = vm.GroupFairness("g").run(found_by_group(A=(10, 8), B=(10, 5)))
    assert few.status == "pass" and few.metrics["confirmed_recall_gap"] == 0
    assert "Recall of 1 is 80% for A and 50% for B, which chance can explain." in few.summary
    small = vm.GroupFairness("g").run(found_by_group(A=(200, 198), B=(200, 172)))
    assert small.status == "pass" and small.metrics["confirmed_recall_gap"] > 0.1
    assert "Recall" not in small.summary
    # The widest gap can rest on a few rows, and the next one be real.
    both = vm.GroupFairness("g").run(found_by_group(A=(10, 9), B=(60, 50), C=(60, 25)))
    assert both.status == "warn" and "83.3% for B and 41.7% for C." in both.summary
    none = vm.GroupFairness("g").run(found_by_group(A=(40, 40), B=(9, 0)))
    assert none.status == "pass" and none.metrics["confirmed_recall_gap"] is None
