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
