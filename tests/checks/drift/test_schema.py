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


def codes(form, n=400, start=1):
    return pd.DataFrame({"id": [form.format(i) for i in range(start, start + n)], "x": range(n)})


@pytest.mark.parametrize(
    "before, now, changed",
    [
        ("{:05d}", "{}", True),  # a spreadsheet took the zeros away
        ("DE-{:04d}", "DE{:04d}", True),
        ("DE-{:04d}", "FR-{:04d}", False),
        ("{:05d}", "{:05d}", False),
    ],
)
@pytest.mark.parametrize("role", ["index", None])
def test_codes_that_are_written_in_another_way(before, now, changed, role):
    old, new = (vm.Dataset(codes(f), index=role and "id") for f in (before, now))
    res = vm.SchemaMatch().run(new, old)
    assert res.metrics["changed_formats"] == changed
    assert res.status == ("warn" if changed else "pass")
    assert ("id is written in another way" in res.summary) == changed


def test_numbers_that_grew_are_written_as_before():
    old, new = codes("A{}", start=1000), codes("A{}", start=9900)
    assert vm.SchemaMatch().run(new, old).status == "pass"
