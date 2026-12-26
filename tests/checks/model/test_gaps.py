"""Rows without a prediction or a probability."""

import numpy as np

import validmetrics as vm
from samples import ds, frame


def test_rows_without_a_prediction_are_reported():
    df = frame(1000)
    df["p"] = np.where(df["a"] + df["b"] > 0, "yes", "no")
    df.loc[df["p"] != df["y"], "p"] = None  # no answer for just those it would get wrong
    gone = int(df["p"].isna().sum())
    rep = vm.performance_suite().run(ds(df, prediction="p"))
    missing, quality = rep["MissingPredictions"], rep["ClassificationQuality"]
    assert quality.metrics["f1"] == 1 and f"{gone} rows have no prediction" in quality.summary
    assert missing.status == "fail" and missing.metrics["missing_rows"] == gone
    assert missing.rows.equals(df["p"].isna())
    some = df.assign(p=df["y"]).astype(object)
    some.loc[:9, "p"], some.loc[5:204, "y"] = None, None  # labels often arrive later
    res = vm.MissingPredictions().run(ds(some, prediction="p"))
    assert res.status == "warn" and res.metrics["unlabelled_share"] == 0.2
    assert res.metrics["scored_rows"] == 795 and "200 rows have no label yet, 20% of" in res.summary
    assert [i["value"] for i in res.blocks[0]["items"]] == [1000, 795]
    loose = vm.MissingPredictions().expect("missing_share", vm.lte(0.05))
    assert loose.run(ds(some, prediction="p")).status == "pass"
