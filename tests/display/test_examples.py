"""The rows behind a finding, and the code that a report offers for it."""

import ast
import json
import re

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, pair01
from validmetrics.display.blocks import clean
from validmetrics.display.examples import pairs_to_draw

SIZE = 1000
PLACES = {  # check: the rows with its problem
    "HiddenMissing": range(30, 45),
    "MissingValues": range(50, 70),
    "SpellingVariants": range(70, 90),
    "NewCategories": range(70, 110),
    "DuplicateRows": range(980, 1000),
}
INDEXES = {
    "numbers": None,
    "shuffled": np.random.default_rng(0).permutation(SIZE),
    "names": [f"id-{i}" for i in range(SIZE)],
    "dates": pd.date_range("2026-01-01", periods=SIZE, freq="h"),
    "repeats": np.arange(SIZE) // 2,
    "two levels": pd.MultiIndex.from_product([range(SIZE // 2), ["a", "b"]]),
}


def messy(index=None):
    df = frame(SIZE, seed=1)
    df.loc[30:44, "a"] = -999
    df.loc[50:69, "b"] = np.nan
    df.loc[70:89, "g"] = "x "
    df.loc[90:109, "g"] = "new"
    df.iloc[980:] = df.iloc[:20].to_numpy()
    return df if index is None else df.set_axis(index)


def run(df, suite=None, **settings):
    return (suite or vm.full_suite()).run(ds(df), ds(frame(3000, seed=2)), **settings)


def example_block(result):
    return next(b for b in result.blocks if b["type"] == "rows")


@pytest.mark.parametrize("kind", INDEXES)
def test_rows_are_those_with_the_problem(kind):
    df = messy(INDEXES[kind])
    report = run(df, vm.integrity_suite() + vm.NewCategories())
    names = df.index.astype(str) if kind == "dates" else df.index
    for check, places in PLACES.items():
        result = report[check]
        assert list(np.flatnonzero(result.rows)) == list(places), check
        assert result.rows.index.equals(df.index) and len(df[result.rows]) == len(places)
        block = example_block(result)
        own = list(places) if kind in ("repeats", "two levels") else [names[p] for p in places]
        assert ast.literal_eval(block["labels"]) == own and block["total"] == len(places)
        assert ("numbered from 0" in block["caption"]) == (kind in ("repeats", "two levels"))
    report.to_html()


def test_examples_mark_the_reason():
    report = run(messy())
    block = example_block(report["SpellingVariants"])
    row, flags = block["rows"][0], block["flags"][0]
    assert [block["columns"][k][0] for k in flags] == ["g"]
    assert row[0] == "70" and row[flags[0]] == "'x '"  # the space at the end can be seen
    twins = example_block(report["DuplicateRows"])
    assert [r[:2] for r in twins["rows"]] == [[str(980 + i), str(i)] for i in range(5)]
    assert twins["caption"] == "Showing 5 of 20 rows."
    gaps = example_block(report["MissingValues"])
    assert all(r[f[0]] is None for r, f in zip(gaps["rows"], gaps["flags"]))


def test_rows_can_stay_out_of_the_report():
    df = messy()
    df["mail"] = [f"person{i}@example.com" for i in range(SIZE)]
    df.loc[980:, "mail"] = df["mail"].iloc[:20].to_numpy()
    check, data = vm.DuplicateRows(), ds(df)
    assert "person3@example.com" in check.run(data)._as_report().to_html()
    result = check.run(data, examples=False)
    assert "person3@example.com" not in result._as_report().to_html()
    assert list(np.flatnonzero(result.rows)) == list(PLACES["DuplicateRows"])
    kinds = {b["type"] for r in run(df, examples=False).results for b in r.blocks}
    assert "rows" not in kinds and "table" in kinds


def test_checks_say_whether_they_find_rows(model):
    report = vm.full_suite().run(*pair01(), model=model)
    finds = {c.id: c.finds_rows for c in vm.full_suite().checks}
    for result in report.results:
        if result.status not in ("skip", "error"):
            assert (result.rows is not None) == finds[result.id], result.id


def test_your_own_check_can_name_rows():
    @vm.check("Large orders")
    def large(ctx):
        a = ctx.current.df["a"]
        return vm.Outcome({"n": int((a > 2).sum())}, "Some are large.", rows=a > 2)

    @vm.check("Too few")
    def too_few(ctx):
        return vm.Outcome({}, "", rows=[True, False])

    df = messy()
    report = vm.Suite("Mine", [large(), too_few()]).run(ds(df))
    assert (df[report["large"].rows]["a"] > 2).all()
    assert example_block(report["large"])["code"] == 'df[report["large"].rows]'
    assert "one per row" in report["too_few"].summary


@pytest.mark.parametrize("kind", ["numbers", "repeats"])
def test_the_fix_solves_the_problem(kind):
    df = messy(INDEXES[kind])
    report, fixed = run(df), []
    for result in report.results:
        if result.fix:
            scope = dict(df=df.copy(), report=report, np=np, pd=pd)
            exec(result.fix, scope)
            assert run(scope["df"])[result.id].status == "pass", (result.id, result.fix)
            fixed.append(result.id)
    assert {"HiddenMissing", "SpellingVariants", "DuplicateRows"} <= set(fixed)


def test_the_code_leaves_alone_what_can_be_right():
    """A report offers code to people who trust it. What it changes must be wrong for sure."""
    rng, n = np.random.default_rng(0), 600
    right = {
        "code": ["A-15", "A15", "B2"],
        "gene": ["AA", "Aa", "aa"],
        "status": ["valide", "validé", "refusé"],
        "region": ["NA", "EU", "ASIA"],
        "allergy": ["none", "nuts", "milk", "eggs"],
        "strand": ["+", "-", "."],
        "change": [-1, 0, 1],
    }
    df = pd.DataFrame({c: rng.choice(np.array(v, dtype=object), n) for c, v in right.items()})
    df["change"], df["price"] = df["change"].astype(int), rng.gamma(2, 60, n).round(2).clip(1, 480)
    df["amount"] = [f"{v:,}" for v in rng.integers(1, 2000, n)]
    df["diagnosis"] = [*map(str, rng.integers(1, 999, n - 60)), *["V57", "E909", "V45"] * 20]
    df["zip"] = [*rng.integers(10_000, 99_999, n - 9), *["01234"] * 9]
    df["note"] = [f"text {i} is fine" for i in range(n - 9)] + ["👍", ":(", "none"] * 3
    df["y"] = ["mild"] * 299 + ["severe"] * 300 + ["none"]
    df.loc[:3, "price"], df.loc[:2, "allergy"], df.loc[3:5, "gene"] = 999.0, "NONE", "aa "
    before = df.copy()
    df.loc[10:14, "region"], df.loc[20:24, "note"], df.loc[30:34, "y"] = "N/A", "?", "Severe "
    report = vm.integrity_suite().run(ds(df))
    for result in report.results:
        if "replace" in result.fix or "to_numeric" in result.fix:
            exec(result.fix, dict(df=df, np=np, pd=pd))
    assert df["region"].isna().sum() == df["note"].isna().sum() == 5
    before.loc[10:14, "region"], before.loc[20:24, "note"] = np.nan, np.nan
    before.loc[30:34, "y"], before.loc[:2, "allergy"] = "severe", "none"
    pd.testing.assert_frame_equal(df, before)


def test_the_moved_limits_let_the_result_pass():
    df, suite = messy(), vm.full_suite()
    report, moved = run(df), 0
    for result in report.results:
        assert bool(result.accept) == (result.status in ("warn", "fail")), result.id
        if result.accept:
            exec(result.accept, dict(suite=suite, vm=vm))
            moved += 1
    again = run(df, suite)
    assert moved > 4 and again.passed and not again.counts["warn"], again


def test_code_names_the_right_check():
    own = vm.DuplicateRows().expect("duplicate_share", vm.lt(0.001))
    suite = vm.Suite("Twice", [vm.DuplicateRows(), own, vm.MissingValues()])
    first, second, gaps = vm.Suite.run(suite, ds(messy())).results
    assert first.fix == "df = df.drop_duplicates()"
    assert first.accept.startswith('suite.checks[0].expect("duplicate_share", vm.lte(0.02)')
    assert second.accept == '.expect("duplicate_share", vm.lte(0.02))'  # goes behind your own
    assert example_block(second)["code"] == "df[report.results[1].rows]"
    assert example_block(gaps)["code"] == 'df[report["MissingValues"].rows]'
    alone = vm.DuplicateRows().run(ds(messy()))
    assert alone.accept.startswith("check.expect(")
    assert example_block(alone)["code"] == "df[result.rows]"
    assert suite["MissingValues"] is suite[vm.MissingValues] is suite["Missing values"]
    with pytest.raises(KeyError, match="Outliers"):
        suite["Outliers"]


def test_a_chart_can_tell_the_values_of_a_narrow_range_apart():
    """Seconds since 1970 are all the same in six digits, and the latitudes of a city in four."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"time": 1767225600 + rng.random(400) * 86400, "lat": 48.8 + rng.random(400) / 10}
    ).assign(far=lambda d: d["lat"] * 1e300, gap=lambda d: d["lat"].where(d["lat"] > 48.85))
    drawn = clean(pairs_to_draw({"current": df}, dict.fromkeys(df, "num"), rows=400))["current"]
    for c, values in drawn.items():
        known = np.array([np.nan if v is None else v for v in values])
        assert np.nanmax(np.abs(known - df[c])) <= 1e-4 * np.ptp(df[c].dropna()), c
        assert len({*values}) > 0.9 * df[c].notna().sum(), c
    page = vm.integrity_suite().run(df).to_html()
    data = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))
    for c in df:
        edges = data["features"][c]["data"]["edges"]
        assert len({*edges}) == len(edges) == 25, c


def test_a_chart_has_no_room_for_long_categories():
    """It draws a few hundred rows, and each of them comes with its category."""
    long = {"x": "word " * 3000 + "a", "y": "word " * 3000 + "b", "z": None}
    df = frame(300).assign(text=lambda d: d["g"].map(long))
    table = df[["g", "text"]]
    sides = {"current": table, "reference": table[::-1]}
    drawn = pairs_to_draw(sides, dict.fromkeys(table, "cat"))
    names = drawn["current"]["text"]
    assert drawn["reference"]["text"] == names[::-1] and max(map(len, names)) < 70
    assert len({*zip(names, df["g"])}) == len({*names}) == 3 and "(missing)" in names
    data = ds(df, cat_features=["text"])
    assert len(vm.full_suite().run(data, data).to_html()) < 1e6


def test_the_largest_number_there_is_stays_a_number():
    """Some programs write it for a gap. Rounded up, it is infinite, which no page can hold."""
    most = float(np.finfo(float).max)
    assert clean([most, -most, 2.0, np.inf, np.nan]) == [most, -most, 2.0, None, None]
    df = pd.DataFrame({"a": [most, -most] * 5 + [*range(90)]})
    assert vm.integrity_suite().run(df).to_html()
