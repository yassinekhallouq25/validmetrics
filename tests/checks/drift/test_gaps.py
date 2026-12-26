"""Gaps that got more."""

import numpy as np

import validmetrics as vm
from samples import ds, frame


def test_new_missing_values():
    cur, ref = frame(seed=1), frame(seed=2)
    ref.loc[ref.index % 5 == 0, "a"] = np.nan
    cur.loc[cur.index % 5 == 1, "a"] = np.nan  # as many as before
    cur.loc[:2, "b"] = np.nan  # so few that it can be chance
    res = vm.NewMissingValues().run(ds(cur), ds(ref))
    assert res.status == "pass" and res.metrics["max_rise"] == 0 and not res.rows.any()
    assert "chance" in res.summary
    cur.loc[:59, "b"] = np.nan
    assert vm.NewMissingValues().run(ds(cur), ds(ref)).status == "warn"
    cur.loc[:179, "b"] = np.nan
    res = vm.NewMissingValues().run(ds(cur), ds(ref))
    assert res.status == "fail" and res.summary == "b went from 0% to 15% missing."
    assert list(np.flatnonzero(res.rows)) == list(range(180)) and set(res.features) == {"b"}
    same = vm.NewMissingValues().run(ds(ref), ds(ref))
    assert (
        same.status == "pass" and same.summary == "No column has more missing values than before."
    )
