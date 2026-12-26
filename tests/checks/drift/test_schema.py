"""Columns that came, went or changed their type."""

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
