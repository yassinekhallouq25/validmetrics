"""Whether a model does as well for one group as for another."""

import numpy as np
import pandas as pd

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
    assert res.left_out == dict.fromkeys(("A, a", "B, b"), "no other group to compare it with")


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
