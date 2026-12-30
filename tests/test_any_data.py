"""What holds for any data, tried on tables and numbers that Hypothesis makes up.

Each test tries the same few cases every time, so that none of them fails by chance. To look
further: ``pytest tests/test_any_data.py --hypothesis-profile=thorough``.
"""

import json
import math
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame
from validmetrics.calc.dates import names_of_dates, names_of_periods
from validmetrics.calc.describe import statistics
from validmetrics.calc.drift import METHODS, measure_drift
from validmetrics.calc.values import GAP
from validmetrics.checks.model.per_row import levels
from validmetrics.core.limits import verdict
from validmetrics.integrations import messages

pytest.importorskip("hypothesis")

from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

WORDS = ["a", "b", "(missing)", "(other)", "(missing value)", "nan", "None", "", "1", "infinity"]
NUMBERS = [np.inf, -np.inf, np.nan, None, 0, 1, 0.1, -1e300, 5e-324, 2**60]
NESTED = [[1], ["a"], [], {"k": 1}, (1, 2), True, pd.NaT]
CLASSES = [["yes", "no"], [0, 1], ["(missing)", "b"], [1, "1", 2], [True, False], "amounts"]
WHOLE = [0, 1, -1, 7, 2**53 - 1, 2**53, 2**53 + 1, -(2**53), -(2**53) - 1, 2**60 + 1, 2**63 - 1]


def some_of(*values):
    return st.lists(st.sampled_from([v for vs in values for v in vs]), min_size=1, max_size=5)


@st.composite
def tables(draw, classes):
    """A few odd values, again and again, next to ordinary numbers."""
    n = draw(st.sampled_from([1, 40, 150]))
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))

    def column(values):
        return pd.Series([values[i] for i in rng.integers(0, len(values), n)], dtype=object)

    df = pd.DataFrame({"x": rng.normal(size=n)})
    df["odd"] = df["x"].astype(object).where(rng.random(n) < 0.8, column(draw(some_of(NUMBERS))))
    df["word"] = column(draw(some_of(WORDS, [None])))
    df["mixed"] = column(draw(some_of(WORDS, NUMBERS, NESTED)))
    if classes == "amounts":
        df["y"], df["p"] = df["x"] * 2, column(draw(some_of(NUMBERS)))
    else:
        df["y"], df["p"] = column([*classes, None]), column(classes)
        df.loc[rng.random(n) < draw(st.sampled_from([0, 0.1, 1])), "p"] = None
    unit = draw(st.sampled_from(["us", "ms", "s", "h", "D"]))
    df["when"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), unit=unit)
    df["tags"], df["said"] = column([["a"], ["b", None], None]), column([["a"], ["b"], [1], None])
    return df


@st.composite
def both_sides(draw):
    classes = draw(st.sampled_from(CLASSES))
    now, before = draw(tables(classes)), draw(st.none() | tables(classes))
    roles = dict(prediction="p", datetime="when", features=["x", "odd", "word", "mixed"])
    task = "regression" if classes == "amounts" else "classification"
    return [None if df is None else ds(df, task=task, **roles) for df in (now, before)]


CHECKS = [
    vm.GroupFairness("word", min_rows=5),
    vm.GroupFairness("odd", control="mixed", min_rows=5),
    vm.SegmentHeatmap("mixed", "odd", min_rows=2),
    vm.MultilabelQuality("tags", "said"),
    vm.QualityOverTime(min_rows=2).named("In short periods"),
    vm.GroupBy(vm.MissingValues(), "word", min_rows=5),
]


@given(both_sides())
def test_any_table_gives_a_report_that_agrees_with_itself(sides):
    rep = (vm.full_suite() + vm.Suite("More", CHECKS)).run(*sides)
    assert rep.counts["error"] == 0, rep
    page, text = rep.to_html(), rep.to_json()
    assert GAP not in page and GAP not in text  # only the package knows this sign
    stored = json.loads(text, parse_constant=lambda sign: pytest.fail(f"{sign} is no JSON"))
    for res, kept in zip(rep.results, stored["checks"]):
        assert res.metrics == kept["metrics"], res.id
        assert [c.value for c in res.conditions] == [c["value"] for c in kept["conditions"]]
        assert all(c.value is not None for c in res.conditions if c.status == "pass"), res.id
        if res.conditions:
            assert res.status == verdict(res.conditions) == kept["status"], res.id


def stored(values, form):
    """The same whole numbers and gaps in one of the ways to store them."""
    if form == "float" and all(v is None or float(v) == v for v in values):
        return pd.Series([np.nan if v is None else float(v) or -0.0 for v in values])
    if form == "text":
        return pd.Series([None if v is None else str(v) for v in values], dtype=object)
    if form == "category":
        return pd.Series(values, dtype="Int64").astype("category")
    return pd.Series(values, dtype="Int64" if form == "Int64" else object)


FORMS = st.sampled_from(["float", "text", "category", "Int64", "objects"])
COLUMNS = st.lists(st.sampled_from([*WHOLE, None]), min_size=2, max_size=30)


@given(COLUMNS, COLUMNS, FORMS, FORMS)
def test_equal_rows_have_the_same_numbers_however_they_are_stored(now, old, form, other):
    sides = [
        vm.Dataset(pd.DataFrame({"id": stored(*s), "x": 1})) for s in ((now, form), (old, other))
    ]
    shared = vm.RowOverlap().run(*sides)
    assert shared.metrics["overlap_rows"] == sum(v in old for v in now)
    if shared.metrics["overlap_rows"]:
        assert shared.rows.tolist() == [v in old for v in now]
    repeats = vm.DuplicateRows().run(sides[0])
    assert repeats.metrics["duplicate_rows"] == len(now) - len({*now})
    for i, v in enumerate(now if repeats.metrics["duplicate_rows"] else []):
        assert repeats.rows[i] == (v in now[:i])


@given(st.none() | st.floats(), st.floats(-1e6, 1e6), st.sampled_from([vm.lt, vm.gte, vm.eq]))
def test_a_number_of_yours_passes_only_when_it_is_one(value, limit, compare):
    data = ds(frame(60).assign(p=lambda d: d["y"]), prediction="p")
    check = vm.ClassificationQuality({"mine": lambda *_: value}).expect("mine", compare(limit))
    res, real = check.run(data), value is not None and math.isfinite(value)
    holds = real and {vm.lt: value < limit, vm.gte: value >= limit, vm.eq: value == limit}[compare]
    assert (res.status == "pass") == holds and res.metrics["mine"] == (value if real else None)
    assert json.loads(res._as_report().to_json())["checks"][0]["metrics"]["mine"] == (
        value if real else None
    )


DRIFT = (vm.FeatureDrift, vm.LabelDrift, vm.PredictionDrift)


@given(st.none() | st.floats(), st.floats() | st.sampled_from([0, 0.0, 1, 5e-324, 1e-300]))
def test_a_drift_measure_of_yours_gets_one_verdict_everywhere(score, limit):
    data = ds(frame(60).assign(p=lambda d: d["a"]), label="b", prediction="p", features=["a"])
    found = [check(lambda ref, cur: score, threshold=limit).run(data, data) for check in DRIFT]
    if not 0 <= limit < math.inf:
        assert {r.status for r in found} == {"error"}
    elif score is None or math.isnan(score):
        assert {r.status for r in found} == {"skip"}
    elif not math.isfinite(score) or score < 0:
        assert {r.status for r in found} == {"error"}
    else:
        drifted = score >= limit if limit else score > 0
        assert [r.status != "pass" for r in found] == [drifted] * 3, found
    assert all(json.loads(r._as_report().to_json()) for r in found)


NUMERIC = st.sampled_from(["auto", *(k for k, m in METHODS.items() if "num" in m.kinds)])


@given(NUMERIC, st.integers(-960, 960), st.sampled_from([0, 0.3, 2]), st.integers(0, 99))
def test_drift_and_averages_do_not_depend_on_the_unit(method, power, shift, seed):
    rng = np.random.default_rng(seed)
    a, b = pd.Series(rng.normal(size=200)), pd.Series(rng.normal(shift, 1, 90))
    unit = 2.0**power  # which changes no digit
    assert measure_drift(a, b, "num", method) == measure_drift(a * unit, b * unit, "num", method)
    one, other = statistics(a), statistics(a * unit)
    assert other["mean"] == one["mean"] * unit and other["std"] == one["std"] * unit


STARTS = st.sampled_from([-(2**62), -7, 0, 2**31, 2**53, 2**57, 2**63])


@given(NUMERIC, STARTS, st.sampled_from([0, 5, 90]), st.integers(0, 99))
def test_drift_of_whole_numbers_does_not_depend_on_where_they_start(method, start, shift, seed):
    """Long IDs differ in digits for which a float has no room."""
    rng, form = np.random.default_rng(seed), np.dtype("int64" if start < 0 else "uint64")
    small = rng.integers(0, 60, 200), rng.integers(0, 60, 90) + shift
    far = (pd.Series(v.astype(form) + form.type(start)) for v in small)
    found = measure_drift(*map(pd.Series, small), "num", method)
    assert measure_drift(*far, "num", method) == found and (shift < 90 or found.drifted)


@given(st.lists(st.floats(), min_size=3, max_size=3))
def test_a_cost_is_a_finite_number_or_an_error(costs):
    data = ds(frame(300).assign(p="yes"), prediction="p")
    each = dict(zip("xyz", costs))
    res = vm.GroupFairness("g", cost=lambda t, p, rows: rows["g"].map(each)).run(data)
    fine = all(math.isfinite(c) and c >= 0 for c in costs)
    assert (res.status != "error") == fine, res


@given(some_of(WORDS, [None]), st.integers(1, 6))
def test_every_category_has_a_name_of_its_own(words, limit):
    s = pd.Series(words * 20, dtype=object)
    names = levels(s, "cat", limit).astype(str).groupby(s.where(s.notna(), GAP)).unique()
    assert (names.str.len() == 1).all()
    assert len({name for (name,) in names}) == min(len(names), limit + 1)  # one for the rest


@given(some_of(NUMBERS, WORDS), st.integers(1, 6))
def test_rows_without_a_number_share_no_group_with_the_others(values, limit):
    s = pd.Series([*values, 1.5] * 20, dtype=object)
    names = levels(s, "num", limit).astype(str)
    assert not {*names[s.isna()]} & {*names[s.notna()]}


@given(
    st.datetimes(datetime(1700, 1, 1), datetime(2200, 1, 1)),
    st.floats(1e-4, 1.5e10),
    st.integers(2, 30),
)
def test_no_two_periods_have_one_name(first, seconds, periods):
    last = min(first + timedelta(seconds=seconds), datetime(2261, 1, 1))
    ends = (pd.Timestamp(t.replace(tzinfo=timezone.utc)) for t in (first, last))
    assert len({*names_of_periods(*ends, periods)}) == periods


PLACES = st.sampled_from(
    [timezone.utc, timezone(timedelta(hours=9)), timezone(-timedelta(hours=5))]
)
MOMENTS = st.datetimes(datetime(2025, 1, 1), datetime(2026, 6, 1), timezones=PLACES)
CLOSE = st.timedeltas(timedelta(0), timedelta(seconds=3)) | st.sampled_from(
    [timedelta(days=k) for k in (0, 1, 365)]
)


@given(MOMENTS, st.lists(CLOSE, max_size=4), PLACES)
def test_no_two_dates_are_written_alike(first, steps, place):
    dates = [first, *(first + step for step in steps), first.replace(tzinfo=place)]
    seen = dict(zip(names_of_dates(dates), dates))
    assert all(seen[name] == when for name, when in zip(names_of_dates(dates), dates))


class Low(vm.Check):
    """A check that can fail by chance, so its alert waits for a second failure."""

    name = "Low values"

    def measure(self, ctx):
        return vm.Measured({"mean": ctx.current.df["x"].mean()})

    def default_conditions(self, found):
        return [vm.Condition("mean", vm.lt(1))]


EVENTS = st.lists(
    st.tuples(st.integers(1, 6), st.sampled_from(["fine", "high", "empty"]), st.booleans()),
    min_size=1,
    max_size=9,
)


@given(EVENTS, st.booleans())
def test_messages_tell_what_is_open_whatever_comes_late_or_gets_lost(events, sized):
    """Batches come in any order and again, and some messages don't arrive.

    sized: whether the suite looks at the size of a batch. An empty one is an alert anyway
    """
    fine = pd.DataFrame({"x": np.zeros(120)})
    batches = {"fine": fine, "high": fine + 5, "empty": fine.iloc[:0]}
    suite, known, lost, results = vm.Suite("Daily", [Low()]), {}, [], []
    suite = suite + vm.BatchSize() if sized else suite

    def post(result, webhook, link):
        if lost[-1]:
            raise ConnectionError("offline")
        told = {name for name, _ in known.values()}
        assert {*result.cleared} <= told, "said to be over, and never told"
        assert result.unresolved != known, "nothing new"
        known.clear()
        known.update(result.unresolved)
        return True

    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setattr(messages, "_post", post)
        monitor = vm.Monitor(fine, history=folder, suite=suite)
        for day, kind, is_lost in events:
            lost.append(is_lost)
            results.append(monitor.check(batches[kind], at=f"2026-01-0{day}"))
            try:
                messages.to_slack(results[-1], "https://example.com/hook")
            except ConnectionError:
                continue
            assert known == results[-1].unresolved
            assert (kind == "empty") == ("BatchSize" in {a.key for a in results[-1].alerts})
            assert not any(messages.to_slack(old, "https://example.com/hook") for old in results)
    with tempfile.TemporaryDirectory() as folder:
        monitor = vm.Monitor(fine, history=folder, suite=suite)
        last = {day: kind for day, kind, _ in events}
        for day in sorted(last):
            in_order = monitor.check(batches[last[day]], at=f"2026-01-0{day}")
        assert in_order.unresolved == results[-1].unresolved and not in_order.late


TEXTS = st.text(max_size=5) | st.sampled_from(["checked", "open", "BatchSize"])
JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | TEXTS,
    lambda inside: st.lists(inside, max_size=3) | st.dictionaries(TEXTS, inside, max_size=3),
    max_leaves=5,
)
ZONES = st.none() | st.timedeltas(timedelta(hours=-23), timedelta(hours=23)).map(timezone)
TIMES = st.builds(lambda when, zone: when.replace(tzinfo=zone).isoformat(), st.datetimes(), ZONES)
SOON = st.timedeltas(timedelta(minutes=2), timedelta(days=2))  # as from a clock that is wrong
TIMES |= SOON.map(lambda ahead: (datetime.now(timezone.utc) + ahead).isoformat())
KNOWN = st.dictionaries(TEXTS, JSON | st.lists(TEXTS, min_size=2, max_size=2), max_size=3)
RECEIPTS = JSON | st.fixed_dictionaries({}, optional=dict(checked=JSON | TIMES, open=JSON | KNOWN))


@pytest.mark.filterwarnings("ignore:The last message was about")
@given(RECEIPTS)
def test_no_receipt_silences_an_alert(receipt):
    """Whatever the file about a destination holds, a new alert gets there, and only once."""
    fine, sent = pd.DataFrame({"x": np.zeros(120)}), []
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        patch.setattr(messages, "_post", lambda result, webhook, link: sent.append(result) or True)
        monitor = vm.Monitor(fine, history=folder, suite=vm.Suite("Daily", [vm.BatchSize()]))
        assert not messages.to_slack(monitor.check(fine, at="2026-01-01"), "https://example.com/h")
        (path,) = (p for p in Path(folder).glob(".delivery-*") if not p.suffix)
        path.write_text(json.dumps(receipt), encoding="utf8")
        broken = monitor.check(fine.iloc[:0], at="2026-01-02")
        for is_new in (True, False):
            assert messages.to_slack(broken, "https://example.com/h") == is_new
    assert [a.name for a in sent[0].alerts] == ["Batch size"]
