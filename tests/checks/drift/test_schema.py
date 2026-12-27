"""Columns that came, went or changed their type."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame01


def test_schema_and_new_categories():
    cur, ref = frame01(seed=1), frame01(seed=2)
    cur["extra"] = 1
    cur.loc[:9, "c"] = "new"
    cur = cur.drop(columns="b")
    schema = vm.SchemaMatch().run(ds(cur), ds(ref))
    assert schema.status == "fail"
    assert schema.metrics["missing_columns"] == schema.metrics["new_columns"] == 1
    assert vm.NewCategories().run(ds(cur), ds(ref)).metrics["affected_columns"] == 1


@pytest.mark.parametrize("column", ["number", "yes", "group", "date"])
def test_gaps_are_no_other_type(column):
    df = pd.DataFrame(
        {
            "number": np.arange(100) * 1.5,
            "yes": np.arange(100) % 2 == 0,
            "group": list("abcde") * 20,
            "date": pd.date_range("2026-01-01", periods=100),
        }
    )
    one_gap = df[column].astype(object).where(df.index != 3, None)
    for other in (one_gap, None, np.nan, pd.NaT):  # an empty column is stored as any of these
        changed = df.assign(**{column: other})
        for sides in ((df, changed), (changed, df)):
            res = vm.SchemaMatch().run(*map(vm.Dataset, sides))
            assert res.status == "pass", f"{other}: {res.blocks[0]['rows']}"
    as_text = vm.SchemaMatch().run(vm.Dataset(df.assign(**{column: df[column].map(str)})), df)
    assert as_text.metrics["changed_types"] == (column != "group")
