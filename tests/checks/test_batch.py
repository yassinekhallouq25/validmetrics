"""Did a batch arrive as it should?"""

import pandas as pd
import pytest

import validmetrics as vm
from samples import frame01, weekly

USUAL = [1000, 1100, 900, 1050]


@pytest.mark.parametrize(
    "rows, usual, status",
    [
        (950, USUAL, "pass"),
        (400, USUAL, "warn"),
        (150, USUAL, "fail"),
        (2500, USUAL, "warn"),
        (300, [1000, 1100, 300, 1050, 290], "pass"),  # as small as every weekend
        (300, USUAL[:2], "pass"),  # two batches don't say what is usual
        (30, [], "warn"),  # too few for any check
    ],
)
def test_batch_size(rows, usual, status):
    res = vm.BatchSize(usual).run(frame01(rows))
    assert res.status == status, res
    assert bool(res.blocks) == (len(usual) >= 3)
    assert res.certain


def test_batch_size_offers_a_limit_that_lets_it_pass():
    check, df = vm.BatchSize(USUAL), frame01(150)
    ns = {"check": check, "vm": vm}
    exec(check.run(df).accept, ns)
    assert check.run(df).status == "pass"


@pytest.mark.parametrize(
    "settings, status, said",
    [
        (dict(previous="2026-01-11", every="7D"), "pass", "The newest row"),
        (dict(previous="2026-01-04", every="7D"), "warn", "One may be missing"),
        (dict(previous="2026-01-04"), "pass", "The newest row"),  # who knows how often they come
        (dict(previous="2026-01-20", every="7D"), "fail", "nothing here is new"),
        (dict(at="2026-01-20", every="7D"), "pass", "The newest row"),
        (dict(at="2026-02-10", every="7D"), "fail", "The newest row"),
    ],
)
def test_batch_dates(settings, status, said):
    res = vm.BatchDates(**settings).run(vm.Dataset(weekly(1), "y", datetime="when"))
    assert res.status == status and said in res.summary, res


def test_batch_dates_need_a_date_and_something_to_compare_it_with():
    df = weekly(1)
    assert vm.BatchDates(previous="2026-01-01").run(vm.Dataset(df, "y")).status == "skip"
    assert vm.BatchDates().run(vm.Dataset(df, "y", datetime="when")).status == "n/a"
    gone = vm.Dataset(df.assign(when=pd.NaT), "y", datetime="when")
    assert vm.BatchDates(previous="2026-01-01").run(gone).summary == "No row has a date"
    with pytest.raises(ValueError, match="length of time"):
        vm.BatchDates(previous="2026-01-01", every="7")


def test_future_dates_do_not_mask_stale_rows():
    def run(days):
        ds = vm.Dataset(pd.DataFrame({"when": days, "x": range(len(days))}), datetime="when")
        return vm.BatchDates(previous="2024-12-31", every="1D", at="2025-01-02").run(ds)

    mixed = run(["2025-01-01", "2099-01-01"])
    assert mixed.status == "warn" and mixed.metrics["since_last"] == 1
    assert "future" in mixed.summary and "missing between" not in mixed.summary
    assert run(["2099-01-01"]).status == "fail"
