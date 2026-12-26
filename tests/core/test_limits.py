"""Limits on what a check measures."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, pair01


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
