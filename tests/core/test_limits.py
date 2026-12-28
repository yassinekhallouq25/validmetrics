"""Limits on what a check measures."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, pair01
from validmetrics.core.limits import Condition, Op, judge, or_usual


def test_conditions_replace_defaults_and_judge():
    cur, ref = pair01(shift=0.8)
    loose = vm.FeatureDrift().expect("drifted_share", vm.lt(0.9))
    assert loose.expect("drifted_features", vm.lte(1)).run(cur, ref).status == "pass"
    assert vm.FeatureDrift().without_defaults().run(cur, ref).status == "info"
    assert vm.FeatureDrift().expect("typo", vm.lt(1)).run(cur, ref).status == "error"
    with pytest.raises(TypeError):
        vm.FeatureDrift().expect("drifted_share", 0.3)


def test_noise_aware_comparison():
    def flip(d, share):
        """Predictions of which exactly this share is wrong."""
        wrong = np.arange(len(d)) % 100 < 100 * share
        opposite = np.where(d["y"] == "yes", "no", "yes")
        return ds(d.assign(p=np.where(wrong, opposite, d["y"])), prediction="p")

    few = vm.ClassificationQuality().run(flip(frame(200, 1), 0.26), flip(frame(200, 2), 0.18))
    assert few.metrics["f1"] < 0.92 * few.metrics["reference_f1"]
    assert few.status == "pass"  # 200 rows cannot prove such a gap
    many = vm.ClassificationQuality().run(flip(frame(9000, 1), 0.26), flip(frame(9000, 2), 0.18))
    assert many.status == "warn"


def test_only_you_know_how_good_is_good_enough():
    df = frame(1000)
    df["p"] = np.where(df["a"] + df["b"] > 0, "yes", "no")
    numbers = pd.DataFrame({"a": range(300), "y": np.arange(300) * 1.5})
    numbers["p"] = numbers["y"] + 2
    for check, data in (
        (vm.ClassificationQuality(), ds(df, prediction="p")),
        (vm.RegressionQuality(), ds(numbers, prediction="p")),
    ):
        first = check.run(data)
        assert first.status == "info" and first.accept.startswith("check.expect(")
        rep = vm.Suite("Mine", [check, vm.MissingPredictions()]).run(data)
        assert "were not judged" in rep._payload()["story"][0]
        exec(first.accept, {"check": check, "vm": vm})
        assert check.run(data).status == "pass"


@pytest.mark.parametrize(
    "op, usual, fine, bad, text",
    [
        (vm.lt(0.3), (0.0, 0.45), [0.4, 0.45], [0.46], "Fails at or above 45% (the reference"),
        (vm.lt(0.3), (0.0, 0.2), [0.29], [0.3], "Fails at or above 30%"),  # never stricter
        (vm.gte(0.6), (0.5, 0.8), [0.5], [0.49], "Fails below 50% (the reference"),
        (vm.eq(0), (0.0, 3.0), [0, 3], [4], "Fails above 300% (the reference"),
        (vm.eq(0), (0.0, 0.0), [0], [1], "Fails if it is not 0%"),
    ],
)
def test_a_limit_gives_way_to_what_is_usual(op, usual, fine, bad, text):
    limit = Condition("v", or_usual(op, *usual))
    for values, status in ((fine, "pass"), (bad, "fail")):
        for v in values:
            assert judge(limit, {"v": v}, "V", "pct").status == status, v
    assert judge(limit, {"v": bad[0]}, "V", "pct").text.startswith(text)


@pytest.mark.parametrize(
    "op, needs",
    [
        (vm.gte(0.5), False),
        (vm.between(0, 1), False),
        (vm.no_more_than_chance(), False),
        (vm.no_worse_than_reference(0.1), True),
        (vm.near_reference(0.1), True),
        (Op(lambda m, k: (m["reference_f1"] - 0.1, None)), True),
        (Op(lambda m, k: (m.get("reference_f1") - 0.1, None)), True),
    ],
)
def test_which_limits_compare_with_the_reference(op, needs):
    assert op.needs_reference({"f1": 0.8, "reference_f1": 0.9}, "f1") == needs


def test_a_limit_on_a_number_of_the_reference():
    good = ds(frame(200).assign(p=lambda d: d["y"]), prediction="p")
    check = vm.ClassificationQuality().expect("reference_f1", vm.gte(0.9))
    assert check.run(good, good).status == "pass"
    alone = check.run(good)
    assert alone.status == "warn" and "reference could not be tested, because" in alone.summary
    typo = vm.ClassificationQuality().expect("reference_f2", vm.gte(0.9)).run(good, good)
    assert typo.status == "error" and "No metric named 'reference_f2'" in typo.summary


def test_noise_that_is_not_finite_makes_no_room():
    """Otherwise any score would be within it."""
    for noise in (np.inf, np.nan):
        found = {"f1": 0.1, "reference_f1": 0.9, "noise.f1": noise}
        limit = Condition("f1", vm.no_worse_than_reference(0.05))
        assert judge(limit, found, "F1", "score").status == "fail"
