"""Types, spelling, symbols, encoding and length."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import block, ds, frame01


def test_junk_broken_and_odd_lengths():
    rng = np.random.default_rng(0)
    names = [f"Customer {i} Müller" for i in range(400)]
    clean = pd.DataFrame({"name": names, "note": ["a < b & c, 50% café"] * 400})
    for check in (vm.JunkText, vm.BrokenText, vm.StringLengths):
        assert check().run(vm.Dataset(clean)).status == "pass", check
    df = clean.copy()
    df.loc[:9, "name"] = "###"
    df.loc[10:19, "name"] = "Customer MÃ¼ller"
    df.loc[20:29, "name"] = "Tom &amp; Jerry"
    df.loc[30:39, "name"] = "bad \ufffd char"
    df.loc[40:49, "name"] = "x" * 400
    assert vm.JunkText().run(vm.Dataset(df)).metrics["max_junk_share"] == pytest.approx(10 / 400)
    broken = vm.BrokenText().run(vm.Dataset(df))
    assert broken.metrics["broken_share"] == pytest.approx(30 / 400)
    problems = {row[1] for row in broken.blocks[0]["rows"]}
    assert problems == {"Wrong encoding", "HTML left in", "Lost characters"}
    assert vm.StringLengths().run(vm.Dataset(df)).metrics["max_odd_share"] >= 10 / 400
    numbers = pd.DataFrame({"a": rng.normal(size=50)})  # no strings, so nothing to look at
    assert vm.JunkText().run(vm.Dataset(numbers)).status == "n/a"


def test_unusual_symbols_are_listed_in_the_order_of_the_text():
    symbols = ["™", "®", "¶", "†", "‡", "◊", "∞", "✓"]
    df = pd.DataFrame({"name": ["Acme " + "".join(symbols), "Other", "Third"]})
    table = vm.BrokenText().run(vm.Dataset(df, cat_features=["name"])).blocks[-1]
    assert [row[1] for row in table["rows"]] == symbols


def test_the_label_can_have_the_same_problems():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": range(600), "y": rng.choice(["spam", "ham"], 600)})
    for check, value in (
        (vm.SpellingVariants, "Spam "),
        (vm.JunkText, "###"),
        (vm.BrokenText, "spÃ¤m"),
    ):
        assert check().run(ds(df)).status == "pass", check
        bad = df.copy()
        bad.loc[:4, "y"] = value
        res = check().run(ds(bad))
        assert res.status == "warn" and list(res.rows[res.rows].index) == [*range(5)], check
        assert not res.features  # it is no feature
        assert check().ignore("y").run(ds(bad)).status == "n/a"
        if "replace" in res.fix:
            scope = dict(df=bad.copy(), np=np)
            exec(res.fix, scope)
            assert check().run(ds(scope["df"])).status == "pass", check


def test_words_among_numbers():
    df = frame01(300).assign(zip=[f"{i % 50 + 100}" for i in range(300)])
    assert vm.MixedTypes().run(ds(df)).status == "pass"
    df.loc[:4, "zip"], df.loc[10:19, "zip"] = "unknown", None
    res = vm.MixedTypes().run(ds(df))
    assert res.summary == "1 column mixes numbers and words." and res.rows.sum() == 5
    scope = dict(df=df.copy(), pd=pd)
    exec(res.fix, scope)
    assert scope["df"]["zip"].isna().sum() == 15
    assert vm.MixedTypes().run(scope["df"]).status == "pass"
    codes = pd.DataFrame({"code": ["1", "2", "A", "B"] * 50})  # with so few, they are names
    assert vm.MixedTypes().run(codes).status == "pass"


def test_numbers_with_a_decimal_comma():
    """As in a file from France or Germany. Read as text, they tell a model next to nothing."""
    real = pd.Series(np.random.default_rng(0).uniform(-5, 5000, 300).round(2))
    for form in ("{:.2f}", "{:,.2f}"):  # and 1.234,50
        text = real.map(form.format).str.translate(str.maketrans(",.", ".,"))
        df = pd.DataFrame({"price": text.where(text.index != 7)})
        res = vm.MixedTypes().run(df)
        assert res.status == "warn" and "numbers with a comma" in res.summary
        scope = dict(df=df.copy(), pd=pd)
        exec(res.fix, scope)
        assert np.allclose(scope["df"]["price"].drop(7), real.drop(7))
        assert vm.MixedTypes().run(scope["df"]).status in ("n/a", "pass")
    thousands = pd.DataFrame({"n": [f"{i},{i}" for i in range(100, 400)]})
    res = vm.MixedTypes().run(thousands)  # 100,100 can also be 100100
    assert res.status == "warn" and not res.fix and "no code" in res.blocks[0]["note"]
    names = pd.DataFrame({"n": [f"Hall {i},{i}" for i in range(300)]})
    assert vm.MixedTypes().run(names).status == "pass"


@pytest.mark.parametrize("value", ["V57", "1,200", "5+", "free", "none", "-", "007"])
def test_no_code_for_numbers_that_would_lose_something(value):
    df = pd.DataFrame({"n": [*map(str, range(100, 400)), *["unknown"] * 5, *[value] * 3]})
    res = vm.MixedTypes().run(df)
    assert res.status == "warn" and not res.fix
    assert res.blocks[0]["note"].endswith(f"would lose values as numbers: n ({value!r}).")
    names = pd.DataFrame({"name": [f"word{i}" for i in range(20)] + ["123", None]})
    res = vm.MixedTypes().run(names)
    assert res.status == "warn" and not res.fix and not res.blocks[0]["note"]


def test_code_only_for_spellings_that_mean_the_same():
    df = pd.DataFrame({"x": range(400), "city": ["Oslo ", "Oslo ", "OSLO", "Bern"] * 100})
    same = vm.SpellingVariants().run(df)
    assert same.fix == 'df["city"] = df["city"].replace({"Oslo ": "Oslo", "OSLO": "Oslo"})'
    assert not same.blocks[0]["note"] and len(same.blocks[0]["columns"]) == 3
    df["code"] = ["A-15", "A-15", "A15", "A 15"] * 100
    df["region"] = ["NA", "NA", "EU", "N/A"] * 100
    res = vm.SpellingVariants().run(df)
    assert res.metrics["variant_groups"] == 2 and res.fix == same.fix
    assert {row[0]: row[-1] for row in res.blocks[0]["rows"]} == {"city": "no", "code": "yes"}
    assert "no code" in res.blocks[0]["note"] and res.rows.sum() == 400


def test_an_emoji_is_no_junk():
    words = [f"text {i} is fine" for i in range(300)]
    fine, odd = (pd.DataFrame({"note": words + more * 9}) for more in (["👍", "€"], ["###", ":("]))
    assert vm.JunkText().run(fine).status == "pass"
    res = vm.JunkText().run(odd)
    assert res.status == "warn" and res.rows.sum() == 18 and not res.fix


@pytest.mark.parametrize("role", ["label", "feature"])
def test_a_number_that_is_text_in_some_rows(role):
    """To a model, 1 and '1' are two categories. It happens when two files are put together."""
    df = pd.DataFrame({"x": range(300), "y": [1, 0, 2] * 100}).astype({"y": object})
    data = ds(df, label="y" if role == "label" else None, task="classification")
    assert vm.MixedTypes().run(data).status == "n/a"  # only numbers, whatever they are stored in
    df.loc[:9, "y"] = df["y"][:10].map(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # what a report says about such a label has its own test
        data = ds(df, label="y" if role == "label" else None, task="classification")
        res = vm.MixedTypes().run(data)
        assert res.summary == "1 column stores some numbers as text."
        assert res.blocks[0]["rows"] == [["y", 1.0, "1, 0, 2 (as text)"]]
        assert list(res.rows[res.rows].index) == [*range(10)]
        scope = dict(df=df.copy(), pd=pd)
        exec(res.fix, scope)
        assert scope["df"]["y"].tolist() == [1, 0, 2] * 100


def test_half_a_character_stops_nothing(tmp_path):
    """Such as an emoji that was cut in two. Python can keep it, but no file can."""
    notes, labels = ["fine", "cut \ud83d", "\ud83d\ude00"] * 100, ["yes", "no \ud800"] * 150
    df = pd.DataFrame({"x": range(300), "note": notes, "y": labels}, dtype=object)
    old = df.iloc[:60].assign(note=lambda d: d["note"].replace({"cut \ud83d": "whole"}))
    rep = vm.full_suite().run(ds(df), ds(old))
    assert rep.counts["error"] == 0, rep
    assert rep["RowOverlap"].metrics["overlap_rows"] == 40
    page = Path(rep.save_html(tmp_path / "r.html")).read_text(encoding="utf-8")
    assert "no \ufffd" in page and "\U0001f600" in page
    rep.to_json(tmp_path / "r.json")
    vm.History(tmp_path / "runs").add(rep)
    path = vm.Reference(ds(df)).save(tmp_path / "ref")
    back = vm.Reference.load(path).dataset.df["note"]
    assert back.tolist()[:3] == ["fine", "cut \ufffd", "\U0001f600"]


@pytest.mark.parametrize(
    "values",
    [
        [1, "1.0000000000000001", 2, "2.0000000000000001"],
        [2**53 + 1, "1.1", 2, "2.1"],
        [1, "1.1", 2, "1.10"],
        [1, "001", 2, "002"],
    ],
)
def test_no_code_when_the_conversion_itself_loses_something(values):
    """A long number is rounded when decimals are beside it, and two texts can become one number."""
    df = pd.DataFrame({"x": pd.Series(values * 100, dtype=object)})
    res = vm.MixedTypes().run(df)
    assert res.status == "warn" and not res.fix
    assert "would lose values as numbers: x" in res.blocks[0]["note"]


def test_code_for_long_numbers_that_stay_whole():
    df = pd.DataFrame({"x": pd.Series([2**53 + 1, "5", 2, "3"] * 100, dtype=object)})
    scope = dict(df=df.copy(), pd=pd)
    exec(vm.MixedTypes().run(df).fix, scope)
    assert scope["df"]["x"].tolist() == [2**53 + 1, 5, 2, 3] * 100


def test_no_pass_when_no_column_has_lengths_to_judge():
    """With few different values, a long one is just a long name."""
    few = pd.DataFrame({"text": ["short"] * 350 + ["x" * 800] * 50})
    res = vm.StringLengths().run(vm.Dataset(few, text_features=["text"]))
    assert res.status == "skip" and "at least 20 different values" in res.summary
    more = few.assign(name=[f"Customer {k}" for k in range(400)])
    assert vm.StringLengths().run(vm.Dataset(more)).status == "pass"


def people(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    status = rng.choice(["Married", "Single", "Divorced"], n)
    return pd.DataFrame({"age": rng.integers(18, 80, n), "status": status, "pay": rng.random(n)})


def test_likely_typos():
    df = people()
    assert vm.SpellingVariants().run(df).status == "pass"
    df.loc[[5, 90], "status"], df.loc[7, "status"] = "Marreid", "Singel"
    res = vm.SpellingVariants().run(df)
    assert res.status == "warn" and res.metrics["likely_typos"] == 2
    assert res.metrics["variant_groups"] == 0 and "'Marreid' for 'Married'" in res.summary
    assert block(res, "Likely typos")["rows"][0] == ["status", "Marreid", 2, "Married"]
    assert np.flatnonzero(res.rows).tolist() == [5, 7, 90]
    assert not res.fix  # two real names can be this close, so you decide
    df["status"] = df["status"].str.replace("Single", "single").where(df.index % 2 == 0, "Single")
    both = vm.SpellingVariants().run(df)
    assert both.metrics["variant_groups"] == 1 and both.metrics["likely_typos"] == 1


def test_the_names_of_the_columns_among_the_rows():
    """Two CSV files that were put together with both of their first lines."""
    df = people(300).round(3)
    again = pd.DataFrame([df.columns], columns=df.columns)
    whole = pd.concat([df, again, df], ignore_index=True)
    res = vm.MixedTypes().run(whole)
    assert res.status == "warn" and res.metrics == {"mixed_columns": 0, "header_rows": 1}
    assert "1 row repeats the column names" in res.summary
    assert np.flatnonzero(res.rows).tolist() == [300]
    scope = {"df": whole.copy(), "pd": pd}
    exec(res.fix, scope)
    assert len(scope["df"]) == 600 and scope["df"]["age"].dtype.kind == "i"
    assert vm.MixedTypes().run(scope["df"]).status == "pass"


def test_what_a_spreadsheet_does_to_long_numbers_and_formulas():
    df = pd.DataFrame({"id": [f"{i:012d}" for i in range(200)], "city": ["Rome", "Oslo"] * 100})
    data = lambda: vm.Dataset(df.copy(), index="id")  # noqa: E731
    assert vm.BrokenText().run(data()).status == "pass"
    df.loc[:19, "id"] = "1.23457E+11"
    df.loc[30:32, "city"] = "#REF!"
    res = vm.BrokenText().run(data())
    assert res.status == "fail" and np.asarray(res.rows).sum() == 23
    assert "Long number cut short in id: '1.23457E+11'" in res.summary


def test_the_chart_of_lengths():
    codes = [f"AB{i:04d}" for i in range(400)]
    res = vm.StringLengths().run(pd.DataFrame({"code": [*codes, *["AB12 and much more text"] * 2]}))
    assert np.asarray(res.rows).sum() == 2 and block(res, "Letters in each value of code")


def _european(v: float) -> str:
    return f"{v:,.2f}".translate(str.maketrans(",.", ".,"))


@pytest.mark.parametrize(
    "written, can_be_parsed",
    [
        (lambda i, v: f"${v:,.2f}", True),
        (lambda i, v: f"-${v:,.2f}" if i % 9 == 0 else f"${v:,.2f}", True),
        (lambda i, v: f"{v:,.2f}", True),
        (lambda i, v: f"{v:.2f}%", True),
        (lambda i, v: f"{_european(v)} €", True),
        (lambda i, v: f"EUR {_european(v)}", True),
        (lambda i, v: "unknown" if i % 50 == 0 else f"£{v:.2f}", True),
        (lambda i, v: f"{v:.2f}%" if i % 2 else f"{v:.2f}", False),  # is it 0.12 or 12?
        (lambda i, v: f"{_european(v)} €" if i % 2 else f"{v:.2f}", False),
        (lambda i, v: f"${v:.2f}" if i % 2 else f"£{v:.2f}", False),
        (lambda i, v: f"${v:.2f}" if i % 2 else f"USD {v:.2f}", True),
        (lambda i, v: f"{v:.2f}%" if i % 2 else f"{v:,.2f}", False),
        (lambda i, v: f"{i}%x", None),
        (lambda i, v: f"{i % 5}0%", None),  # a few levels are categories
    ],
)
def test_money_and_percentages(written, can_be_parsed):
    """Read as text, each amount is a category of its own."""
    v = np.random.default_rng(0).gamma(2, 900, 300).round(2)
    df = pd.DataFrame({"price": [written(i, x) for i, x in enumerate(v)]})
    res = vm.MixedTypes().run(ds(df, label=None))
    if can_be_parsed is None:
        assert res.status == "pass"
        return
    assert res.status == "warn" and "numbers in a way such as" in res.summary
    assert bool(res.fix) == can_be_parsed
    if res.fix:
        scope = {"df": df.copy(), "pd": pd}
        exec(res.fix, scope)
        got = scope["df"]["price"]
        assert np.allclose(got.abs()[got.notna()], v[got.notna()])
        assert got.isna().sum() == df["price"].eq("unknown").sum()
