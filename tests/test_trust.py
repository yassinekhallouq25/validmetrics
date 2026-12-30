"""What has to hold for any table: a pass doesn't depend on where a column stands or how large its
numbers are, and code that removes rows only removes copies."""

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm

pytest.importorskip("hypothesis")

from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

SEEDS = st.integers(0, 10_000)


def table(rng, n=300):
    """Numbers that are multiples of 1/64, so that a float holds them exactly also when moved."""
    values = (rng.normal(size=(n, 3)) * 64).round() / 64
    return pd.DataFrame(values, columns=list("abc")).assign(g=rng.choice(["x", "y"], n))


@given(SEEDS, st.integers(-(2**40), 2**40))
def test_moving_all_numbers_changes_no_overlap(seed, far):
    rng = np.random.default_rng(seed)
    ref, cur = table(rng), table(rng)
    cur.iloc[:40] = ref.iloc[:40]
    cur.loc[20:39, "a"] += 1 / 4096  # nearly equal

    def found(by):
        moved = (d.assign(**{c: d[c] + by for c in "abc"}) for d in (cur, ref))
        metrics = vm.RowOverlap().run(*map(vm.Dataset, moved)).metrics
        return metrics["overlap_rows"], metrics["near_overlap_rows"]

    assert found(0) == found(far) == (20, 20)


@given(SEEDS)
def test_the_order_of_the_columns_changes_nothing(seed):
    rng = np.random.default_rng(seed)
    now, old = (pd.DataFrame(rng.normal(size=(400, 8)), columns=list("abcdefgh")) for _ in "ab")
    for df in (now, old):
        df["sum"] = df["a"] + df["b"]
    now.loc[:9, "sum"] += 3
    now.loc[20:59, "c"], now.loc[60:99, "d"], now.loc[100:120, "d"] = 0.5, 0.25, 0.75
    mixed = list(rng.permutation(now.columns))
    for check in (vm.BrokenRules, vm.FilledGaps, vm.ValueSpikes):
        one = check().run(vm.Dataset(now), vm.Dataset(old))
        other = check().run(vm.Dataset(now[mixed]), vm.Dataset(old[mixed]))
        assert one.status == other.status == "warn", check
        assert set(one.features) == set(other.features) and (one.rows == other.rows).all()


@given(SEEDS, st.booleans(), st.booleans())
def test_only_copies_are_removed(seed, dated, gaps):
    rng = np.random.default_rng(seed)
    n = 120
    df = table(rng, n).assign(id=np.arange(n), when=pd.date_range("2024-01-01", periods=n))
    twins = rng.choice(n, 20, replace=False)
    for k, (one, other) in enumerate(zip(twins[:10], twins[10:])):
        df.loc[other, "id"] = df.loc[one, "id"]
        if k % 2:
            df.loc[other] = df.loc[one]
    if rng.random() < 0.5:  # then all of them are copies
        df = df.drop(twins[10::2]).reset_index(drop=True)
    if gaps:
        df.loc[rng.random(len(df)) < 0.2, "when"] = pd.NaT
    data = vm.Dataset(df, index="id", datetime="when" if dated else None)
    for check in (vm.RepeatedIds(), vm.RepeatedIds(strict=True), vm.DuplicateRows()):
        res = check.run(data)
        if not res.fix:
            continue
        scope = {"df": df, "result": res}
        exec(res.fix, scope)
        cols = data.features if isinstance(check, vm.DuplicateRows) else list(df)
        kept = {str(row) for row in scope["df"][cols].itertuples(index=False)}
        gone = [str(r) for r in df[cols].drop(scope["df"].index).itertuples(index=False)]
        assert len(gone) and set(gone) <= kept, check


@pytest.mark.parametrize("check", [vm.FilledGaps, vm.BrokenRules, vm.DateGaps, vm.ValueSpikes])
def test_too_little_data_is_no_pass(check):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(20, 4)), columns=list("abcd"))
    data = vm.Dataset(df.assign(when=pd.date_range("2024-01-01", periods=20)), datetime="when")
    assert check().run(data, data).status == "skip"
