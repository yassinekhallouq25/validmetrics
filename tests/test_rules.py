"""Rules for rows."""

import re
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from validmetrics import rules as r


@pytest.mark.parametrize(
    "rule,good,bad",
    [
        (r.in_range(0, 10), [0, 10, 5.5], [-1, 11]),
        (r.in_range(low=1), [1, 99], [0]),
        (r.in_list(["a", "b"]), ["a"], ["c"]),
        (r.not_in_list(["a"]), ["b"], ["a"]),
        (r.length(2, 3), ["ab", "abc"], ["a", "abcd"]),
        (r.contains(["cat", "dog"]), ["my CAT"], ["bird"]),
        (r.contains(["cat", "dog"], how="all"), ["cat dog"], ["cat"]),
        (r.excludes("cat"), ["dog"], ["Cats"]),
        (r.has_words("cat"), ["a cat!"], ["concat"]),
        (r.no_words(["C++"]), ["I use C"], ["I use c++."]),
        (r.begins_with("a"), ["ab"], ["ba"]),
        (r.ends_with("a"), ["ba"], ["ab"]),
        (r.matches(r"^\d+$"), ["12"], ["1a"]),
        (r.matches(r"\d+", whole=True), ["12"], ["1a"]),
        (r.has_link(), ["see https://a.b/c", "HTTPS://A.B"], ["see a.b"]),
        (r.is_json(), ['{"a": 1}', "3", "null"], ["{a: 1}", "", "NaN", '{"a": -Infinity}']),
        (
            r.has_json_keys({"a": "integer"}),
            ['{"a": 1, "b": 2}'],
            ['{"a": true}', '{"b": 1}', "[1]"],
        ),
        (r.has_json_keys({"a": "number"}, exact=True), ['{"a": 1.5}'], ['{"a": 1, "b": 2}']),
        (r.is_python(), ["x = 1"], ["x ="]),
        (r.custom("even", lambda v: v % 2 == 0), [2], [3]),
    ],
)
def test_rules(rule, good, bad):
    df = pd.DataFrame({"v": pd.Series([*good, *bad, None], dtype=object)})
    assert rule(df, "v").tolist()[:-1] == [True] * len(good) + [False] * len(bad)
    assert rule(df, "v").isna().iloc[-1]


def test_one_gap_leaves_whole_numbers_whole():
    """To pandas, 75001 becomes 75001.0 when another cell of the column is empty."""
    df = pd.DataFrame({"zip": [75001, None, 1234], "words": [["75001"], [], []]})
    seen = []
    rules = [
        r.matches(r"^\d{5}$"),
        r.length(5, 5),
        r.ends_with("1"),
        r.has_words_from("words"),
        r.custom("short", lambda v: seen.append(v) or len(str(v)) == 5),
    ]
    for rule in rules:
        assert rule(df, "zip").tolist() == [True, pd.NA, False], rule.name
    assert [type(v) for v in seen] == [int, int]
    assert rules[0](df[["zip"]].dropna(), "zip").tolist() == [True, False]  # decimals all the same
    half = pd.DataFrame({"v": [0.5, 1.0, None]})
    assert r.matches(r"^0\.5$")(half, "v").tolist() == [True, False, pd.NA]


@pytest.mark.parametrize("form", [None, "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "Europe/Paris"])
def test_a_range_of_dates(form):
    times = ("2025-12-31 23:00", "2026-01-01 00:00", "2026-01-31 15:00", None)
    when = pd.Series([*map(pd.Timestamp, times)])
    if form == "Europe/Paris":
        when = when.dt.tz_localize(form)
    elif form:
        when = when.dt.strftime(form)
    df = pd.DataFrame({"day": when})

    def follow(low, high):
        rule = r.in_range(low, high)
        return rule(df, "day").tolist()[:3]

    for low, high in (("2026-01-01", "2026-01-31"), ("01/01/2026", date(2026, 1, 31))):
        assert follow(low, high) == [False, True, True]  # with all of the last day
    assert follow("2026-01-01", pd.Timestamp("2026-01-31")) == [False, True, False]
    assert follow("2026-01-01", "2026-01-31 15:00") == [False, True, True]
    assert follow(None, "2026-01-01 00:00") == [True, True, False]
    assert follow(date(2026, 1, 2), None) == [False, False, True]
    assert r.in_range("2026-01-01", "2026-01-31").name == "is from 2026-01-01 to 2026-01-31"


@pytest.mark.parametrize(
    "answer,good",
    [
        *((v, True) for v in (True, np.True_, 1, 1.0, ["x"], re.match("x", "x"))),
        *((v, False) for v in (False, np.False_, 0, None, np.nan, pd.NA, pd.NaT, [], ())),
    ],
)
def test_what_counts_as_a_yes(answer, good):
    """nan does to Python, so a rule that could not tell let every row pass."""
    df = pd.DataFrame({"x": [1, 2, None]})
    rule = r.custom("mine", lambda v: answer)
    assert rule(df, "x").tolist() == [good, good, pd.NA]
    assert vm.RowRules({"x": rule}).run(df).status == ("pass" if good else "fail")
    if not isinstance(answer, (list, tuple)):
        own = r.Rule("mine", lambda df, column: [answer, True])
        assert own(df, "x").tolist() == [good, True, pd.NA]


@pytest.mark.parametrize("rule", [r.custom("mine", str), r.Rule("mine", lambda df, c: ["no"] * 2)])
def test_a_text_is_no_answer(rule):
    df = pd.DataFrame({"x": [False, True]})
    with pytest.raises(ValueError, match="a rule has to say True or False, and not '(False|no)'"):
        r.apply(df, {"x": rule})
    assert vm.RowRules({"x": rule}).run(df).status == "error"


@pytest.mark.parametrize("form", [None, "%Y-%m-%d %H:%M", "object", "Europe/Paris"])
def test_a_list_of_dates(form):
    """pandas 3 no longer finds a text in a column of dates, so nothing was ever on such a list."""
    when = pd.Series([*map(pd.Timestamp, ("2026-01-31 00:00", "2026-01-31 15:00", "2026-02-01"))])
    if form == "Europe/Paris":
        when = when.dt.tz_localize(form)
    elif form == "object":
        when = pd.Series([*when.dt.date], dtype=object)
    elif form:
        when = when.dt.strftime(form)
    df = pd.DataFrame({"day": when})
    days = ["2026-01-31", "31/01/2026", date(2026, 1, 31)]
    for day in days[-1:] if form and "%" in form else days:  # a column of texts can hold anything
        assert r.in_list([day])(df, "day").tolist() == [True, True, False], day
        assert r.not_in_list(["2020-01-01", day])(df, "day").tolist() == [False, False, True]
    if form in (None, "Europe/Paris"):  # with a time, it is this moment and not the day
        for moment in (pd.Timestamp("2026-01-31 15:00"), "2026-01-31 15:00"):
            assert r.in_list([moment])(df, "day").tolist() == [False, True, False]


def test_a_day_without_a_midnight():
    """In Havana, the summer time begins at 0 o'clock."""
    day = pd.DataFrame({"day": pd.to_datetime(["2026-03-08 05:00", "2026-03-07 12:00"])})
    day["day"] = day["day"].dt.tz_localize("America/Havana")
    assert r.in_range("2026-03-08", "2026-03-08")(day, "day").tolist() == [True, False]
    assert r.in_list(["2026-03-08"])(day, "day").tolist() == [True, False]


@pytest.mark.parametrize(
    "column,listed,want",
    [
        ([2**53, 2**53 + 1, 1], [2**53 + 1, 0.5], [False, True, False]),
        ([1, 2, 3], ["1", 2.0, "03"], [True, True, False]),
        (["1", "2.5", "x"], [1, 2.5], [True, True, False]),
        (pd.Series([0.1, 0.5, 2], dtype="float32"), [0.1, 2], [True, False, True]),
        ([True, False], [True], [True, False]),
        (pd.Series(["x", "y"], dtype="category"), ["x", 5], [True, False]),
        ([Decimal("1.50"), Decimal("2")], [1.5], [True, False]),
        ([(1, 2), (3,)], [(1, 2)], [True, False]),
        (["007", "7"], [7], [False, True]),
        (["None", "nan", "x"], [None, np.nan, "x"], [False, False, True]),
    ],
)
def test_a_list_and_a_column_can_store_the_same_in_two_ways(column, listed, want):
    df = pd.DataFrame({"x": pd.Series(column)})
    assert r.in_list(listed)(df, "x").tolist() == want
    assert r.not_in_list(listed)(df, "x").tolist() == [not v for v in want]


def test_a_range_needs_two_ends_of_one_kind():
    for low, high in ((0, "2026-01-31"), ("a", None), ("0", "10"), ("2026-01-01", 5)):
        with pytest.raises(ValueError, match="in_range"):
            r.in_range(low, high)


def test_a_rule_of_your_own_gets_the_values_as_you_have_them():
    df = pd.DataFrame({"price": [Decimal("1.50"), Decimal("1.505")], "day": [date(2026, 1, 1)] * 2})
    rules = {
        "price": r.custom("cents", lambda v: -v.as_tuple().exponent <= 2),
        "day": r.custom("this year", lambda v: v >= date(2026, 1, 1)),
    }
    res = vm.RowRules(rules).run(df)
    assert list(res.metrics[f"pass.{c}"] for c in ("price cents", "day this year")) == [0.5, 1]
    assert res.rows.tolist() == [False, True]


def test_rules_across_columns():
    df = pd.DataFrame(
        {
            "a": ["x", "y"],
            "same": ["x", "z"],
            "list": [["x", "q"], ["q"]],
            "j": ['{"p":1,"q":2}', "1"],
            "k": ['{"q": 2, "p": 1}', "2"],
            "t": ["red car", "blue car"],
            "w": [["Red"], ["green"]],
        }
    )
    for rule, column in (
        (r.equals("same"), "a"),
        (r.in_column("list"), "a"),
        (r.json_equals("k"), "j"),
        (r.has_words_from("w"), "t"),
    ):
        assert rule(df, column).tolist() == [True, False], rule.name
    for rule, column in ((r.not_in_column("list"), "a"), (r.no_words_from("w"), "t")):
        assert rule(df, column).tolist() == [False, True], rule.name
    assert r.unique()(pd.DataFrame({"a": [1, 1, 2]}), "a").tolist() == [False, False, True]
    assert r.not_null()(pd.DataFrame({"a": [1, None]}), "a").tolist() == [True, False]
    assert r.broken("hi", [r.length(5), r.contains("h")]) == ["has at least 5 characters"]


@pytest.mark.parametrize("gap", [None, np.nan, pd.NA, pd.NaT, [], [None], [np.nan, pd.NA]])
def test_nothing_in_the_other_column(gap):
    """Each kind of gap is an empty list: nothing equals it, is in it, or is a word of it."""
    df = pd.DataFrame({"a": ["None of them", "x"]})
    df["b"] = pd.Series([gap, "x"], dtype=object)
    for rule, want in (
        (r.in_column("b"), False),
        (r.not_in_column("b"), True),
        (r.has_words_from("b"), False),
        (r.no_words_from("b"), True),
        *([] if isinstance(gap, list) else [(r.equals("b"), False)]),
    ):
        found = rule(df, "a").tolist()
        assert found == [want, not rule.name.startswith(("is not", "does not"))], rule.name


def test_a_list_can_be_an_array():
    """That is how a file of Parquet holds one."""
    lists = [["a", "b"], ["b"], []]
    df = pd.DataFrame({"x": lists, "one": ["a", "a", "a"]})
    df["y"] = pd.Series([np.array(["a", "b"]), np.array(["c"]), np.array([])], dtype=object)
    df["z"] = pd.Series([np.array(v) for v in lists], dtype=object)
    assert r.equals("y")(df, "x").tolist() == r.equals("y")(df, "z").tolist() == [True, False, True]
    assert r.equals("z")(df, "x").all() and r.equals("x")(df, "z").all()
    assert r.in_column("y")(df, "one").tolist() == r.in_column("x")(df, "one").tolist()


@pytest.mark.parametrize(
    "one,other,same",
    [
        ('{"x": [true]}', '{"x": [1]}', False),  # which is the same to Python
        ("false", "0", False),
        ("1e400", "2e400", False),  # as floats, both are infinite
        ("1e400", "10E+399", True),
        ("9007199254740993", "9007199254740992", False),
        ("0.1", "0.10000000000000000001", False),
        ("[1, 0.5]", "[1.0,5e-1]", True),
        ('{"a": 1, "b": {"c": null}}', '{"b": {"c": null}, "a": 1}', True),
        ('{"a": null}', "{}", False),
        ("[1, 2]", "[2, 1]", False),
        ("[" * 900 + "]" * 900, "[ " * 900 + "]" * 900, True),
        ("1e" + "9" * 30, "2e" + "9" * 30, False),  # beyond every number there is
        ("NaN", "NaN", False),
    ],
)
def test_the_same_json(one, other, same):
    df = pd.DataFrame({"a": [one, other], "b": [other, one]})
    assert r.json_equals("b")(df, "a").tolist() == [same, same]


def test_sql_rule():
    pytest.importorskip("sqlglot")
    df = pd.DataFrame({"q": ["SELECT a FROM t WHERE b = 1", "SELECT FROM WHERE", "hello"]})
    assert r.is_sql()(df, "q").tolist() == [True, False, False]


def test_row_rules():
    df = pd.DataFrame({"age": [20, 30, 200, None], "mail": ["a@b.c", "x", "c@d.e", "e@f.g"]})
    rules = {"age": r.in_range(0, 120), "mail": [r.matches("@"), r.not_null()]}
    res = vm.RowRules(rules).run(vm.Dataset(df))
    assert res.status == "fail" and res.metrics["pass_share"] == 0.5
    assert [row[0] for row in res.blocks[1]["rows"]] == ["1", "2"]
    assert list(res.rows) == [False, True, True, False]
    assert vm.RowRules({"mail": r.not_null()}).run(vm.Dataset(df)).status == "pass"


def test_rules_of_the_same_kind():
    """Each one counts, whatever it is called."""
    df = pd.DataFrame({"x": [1, 2, 3, 3]})
    rules = {"x": [r.in_list([1, 2]), r.in_list([2, 3]), r.in_list([2, 3])]}
    names = ["x is one of 1, 2", "x is one of 2, 3", "x is one of 2, 3 (2)"]
    assert list(r.apply(df, rules)) == names
    res = vm.RowRules(rules).run(df)
    assert [res.metrics[f"pass.{name}"] for name in names] == [0.5, 0.75, 0.75]
    assert res.status == "fail" and list(res.rows) == [True, False, True, True]
    assert r.broken(3, rules["x"]) == ["is one of 1, 2"]
    assert r.not_in_list(list("abcde")).name == "is none of 'a', 'b', 'c' and 2 more"
    with pytest.raises(TypeError, match="is not a rule"):
        vm.RowRules({"x": [r.unique]})
    for what in (lambda d: d > 0, "x > 0", None):
        with pytest.raises(TypeError, match="is not a rule"):
            vm.RowRules({"x": what})
    with pytest.raises(TypeError, match="which column each rule is for"):
        vm.RowRules([r.unique()])


def test_a_rule_that_cannot_run_is_named():
    df = pd.DataFrame({"x": [1, 0], "y": [1, 2]})
    rules = {"y": r.in_range(0, 9), "x": r.custom("fine", lambda v: 1 / v > 0)}
    with pytest.raises(ValueError, match='The rule "x fine" failed with ZeroDivisionError'):
        r.apply(df, rules)
    assert '"x fine"' in vm.RowRules(rules).run(df).summary


def test_a_share_says_of_what_it_is():
    """One wrong value next to 199 gaps: 99.5% of all rows break no rule, and not one follows it."""
    df = pd.DataFrame({"x": [42, *[None] * 199], "y": range(200)})
    check = vm.RowRules({"x": r.in_range(0, 5)})
    res = check.expect("pass_share", vm.gte(0.99)).run(df)
    assert res.status == "pass" and res.metrics["pass_share"] == 0.995
    assert res.metrics["judged_rows"] == 1 and res.metrics["judged_pass_share"] == 0
    assert res.summary == (
        "1 row breaks a rule, 100% of the 1 with a value to judge. 199 missing values were not "
        "judged."
    )
    assert check.expect("judged_pass_share", vm.gte(0.99)).run(df).status == "fail"
    full = vm.RowRules({"y": r.in_range(0, 99)}).run(df)
    assert full.summary == "50% of rows follow every rule." and full.metrics["judged_rows"] == 200
    assert full.metrics["judged_pass_share"] == full.metrics["pass_share"] == 0.5
    assert full.labels["pass.y is from 0 to 99"][0] == "Values that follow: y is from 0 to 99"


def test_rules_without_values_to_judge():
    df = pd.DataFrame({"x": [None] * 20, "y": [1.0, None] * 10}, dtype=float)
    nothing = vm.RowRules({"x": r.in_range(0, 1)}).run(df)
    assert nothing.status == "skip" and "x is from 0 to 1 (no values)" in nothing.summary
    rules = {"x": r.in_range(0, 1), "y": r.in_range(0, 9)}
    res = vm.RowRules(rules).run(df)
    assert res.status == "pass" and res.summary == (
        "No value breaks a rule. 30 missing values were not judged. Not checked: x is from 0 to 1 "
        "(no values)."
    )
    assert res.metrics["coverage"] == 0.5 and res.metrics["judged.y is from 0 to 9"] == 0.5
    assert vm.RowRules(rules).expect("coverage", vm.eq(1)).run(df).status == "fail"
    gate = vm.RowRules(rules).expect("pass.x is from 0 to 1", vm.gte(1)).require().run(df)
    assert gate.status == "fail" and "because its column has no values" in gate.summary
    present = vm.RowRules({"y": [r.in_range(0, 9), r.not_null()]}).run(df)
    assert present.summary == "50% of rows follow every rule."  # not_null judges every gap


@pytest.mark.parametrize("answer", [np.inf, -np.inf, -1, 2, 2.5, Decimal("Infinity"), b"False"])
def test_invalid_numeric_or_byte_answers_are_errors(answer):
    rule = r.custom("invalid", lambda _: answer)
    with pytest.raises(TypeError, match="True or False"):
        r.broken(1, rule)
    assert vm.RowRules({"x": rule}).run(pd.DataFrame({"x": [1]})).status == "error"


@pytest.mark.parametrize("zone", ["Asia/Tokyo", "America/New_York", "UTC", None])
@pytest.mark.parametrize("day", ["2026-03-08", "2026-11-01"])
def test_whole_local_day_agrees_for_one_value_and_a_batch(day, zone):
    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=1)
    values = pd.DatetimeIndex([start, end - pd.Timedelta(1, "ns"), end]).tz_localize(zone)
    frame = pd.DataFrame({"t": values})
    rule = r.in_range(day, day)
    expected = [True, True, False]
    assert r.apply(frame, {"t": rule}).iloc[:, 0].tolist() == expected
    assert [not r.broken(value, rule) for value in values] == expected
    assert r.broken(values[1], r.in_range(day, day + " 23:59:59"))
