"""Rules that each row must satisfy. Used by the ``RowRules`` check, or on their own with ``apply``.

from validmetrics import rules as r
r.apply(df, {"email": [r.matches(r".+@.+")], "age": [r.in_range(0, 120)]})
"""

from __future__ import annotations

import ast
import json
import re
from datetime import date
from decimal import Decimal
from numbers import Number
from typing import Any, Callable, Iterable, List, NamedTuple

import numpy as np
import pandas as pd
from pandas.api import types as pt
from pandas.api.types import is_list_like

from .calc.dates import date_of, timestamps
from .calc.storage import plain, with_columns, without_sparse
from .calc.text import LINK
from .calc.values import EXACT, categories, name_of
from .errors import lacking
from .wording import numbered


class Rule:
    """A name and a function of (frame, column) that returns True for good rows. A row without an
    answer, such as nan, is not good.

    Missing values are left out of every rule except ``not_null``: whether a value
    may be missing and whether it is valid are separate questions.
    """

    def __init__(self, name: str, fn: Callable, on_missing=None):
        self.name, self.fn, self.on_missing = name, fn, on_missing

    def __call__(self, df: pd.DataFrame, column) -> pd.Series:
        s = df[column]
        if self.on_missing == "judge":
            good = _verdicts(self.fn(df, column))
            return pd.Series(good, index=s.index).astype("boolean")
        here = s.notna()
        out = pd.Series(pd.NA, index=s.index, dtype="boolean")
        if here.any():
            known = df if here.all() else _without_gaps(df, column, here)
            out[here] = _verdicts(self.fn(known, column))
        return out


# ---- shared by the rules below ----


def _verdicts(answers) -> np.ndarray:
    """What a rule said about each row, as True and False."""
    said = np.asarray(answers)
    return said if said.dtype == bool else np.array([_is_good(v) for v in said], dtype=bool)


def _is_good(answer) -> bool:
    """To Python, nan and the text "False" would both count as True."""
    if _is_gap(answer):
        return False
    if isinstance(answer, (str, bytes)) or (isinstance(answer, Number) and answer not in (0, 1)):
        raise TypeError(f"a rule has to say True or False, and not {str(answer)!r}")
    return bool(answer)


def _is_gap(v) -> bool:
    """Whether there is no value. A list is one, whatever is in it."""
    return not is_list_like(v) and pd.isna(v)


def _without_gaps(df: pd.DataFrame, column, here: pd.Series) -> pd.DataFrame:
    """The rows with a value. One gap makes pandas store the zip code 75001 as 75001.0, and here it
    is a whole number again."""
    known = df[here]
    v = known[column]
    if pt.is_float_dtype(v) and ((v % 1 == 0) & (v.abs() <= EXACT)).all():
        known = with_columns(known, {column: v.astype("int64")})
    return known


def _text(name, test) -> Rule:
    return Rule(name, lambda df, c: [bool(test(name_of(v))) for v in df[c]])


def _pairs(name, other, test) -> Rule:
    """A rule that compares each value with another column of the same row."""
    return Rule(name, lambda df, c: [test(a, b) for a, b in zip(df[c], df[other])])


def _list(words) -> list:
    return [words] if isinstance(words, str) else list(words)


def _show(values) -> str:
    """The first three of them: 'a', 'b', 'c' and 2 more."""
    every = [repr(str(v)) if isinstance(v, str) else str(v) for v in _list(values)]
    more = f" and {len(every) - 3} more" if len(every) > 3 else ""
    return ", ".join(every[:3]) + more


def _joiner(how: str) -> Callable:
    if how not in ("any", "all"):
        raise ValueError("how must be 'any' or 'all'")
    return any if how == "any" else all


def _whole_word(word: str, ignore_case: bool = True):
    # Lookarounds, not \b, so that words such as 'C++' work.
    return re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.I if ignore_case else 0)


# ---- any value ----


def not_null() -> Rule:
    return Rule("is present", lambda df, c: df[c].notna(), on_missing="judge")


def unique() -> Rule:
    return Rule("is unique", lambda df, c: ~df[c].duplicated(keep=False))


def in_range(low=None, high=None) -> Rule:
    """From ``low`` to ``high``, with both of them. They can be numbers, or dates such as
    "2026-01-31". Without a time, all of the last day counts."""
    ends = [end for end in (low, high) if end is not None]
    dates = [not isinstance(end, Number) for end in ends]
    if any(dates) and not all(dates):
        raise ValueError(f"in_range needs two numbers or two dates, not {low!r} and {high!r}")
    if any(dates):
        return _between_dates(low, high)

    def fn(df, c):
        v = pd.to_numeric(df[c], errors="coerce")
        good = v.notna()
        if low is not None:
            good = good & (v >= low)
        if high is not None:
            good = good & (v <= high)
        return good.to_numpy()

    return Rule(_range(low, high), fn)


def _range(low, high) -> str:
    if high is None:
        return f"is at least {low}"
    return f"is at most {high}" if low is None else f"is from {low} to {high}"


def _between_dates(low, high) -> Rule:
    first, last = (None if end is None else date_of(end) for end in (low, high))
    for end, read in ((low, first), (high, last)):
        if end is not None and read is None:
            raise ValueError(f"in_range takes numbers or dates, not {end!r}")
    whole_day = _is_day(high)
    if whole_day:
        last += pd.Timedelta(1, "D")

    def fn(df, c):
        series = df[c]
        dates = plain(series) if series.dtype == object else None
        when = timestamps(dates if pt.is_datetime64_any_dtype(dates) else series)
        good = when.notna()
        if first is not None:
            good &= when >= _on_clock_of(when, first)
        if last is not None:
            end = _on_clock_of(when, last)
            good &= when < end if whole_day else when <= end
        return good.to_numpy()

    return Rule(_range(low, high), fn)


def _is_day(v) -> bool:
    """Whether it is a date without a time."""
    return type(v) is date or isinstance(v, str) and len(v.strip()) <= 10


def _on_clock_of(when: pd.Series, moment: pd.Timestamp) -> pd.Timestamp:
    """Without a time zone, a date is in that of the column. In a few places, the day on which the
    summer time begins has no midnight, and starts an hour later."""
    if moment.tzinfo:
        return moment
    return moment.tz_localize(when.dt.tz, ambiguous=True, nonexistent="shift_forward")


def in_list(values: Iterable) -> Rule:
    """One of these values, where 1 and "1" are the same. In a column of dates, they can be texts
    such as "2026-01-31". Without a time, that is the whole day."""
    values = list(values)
    return Rule(f"is one of {_show(values)}", lambda df, c: _is_one_of(df[c], values))


def not_in_list(values: Iterable) -> Rule:
    values = list(values)
    return Rule(f"is none of {_show(values)}", lambda df, c: ~_is_one_of(df[c], values))


def _is_one_of(s: pd.Series, values: list) -> np.ndarray:
    dates = plain(s) if s.dtype == object else s
    if pt.is_datetime64_any_dtype(dates) or any(isinstance(v, date) for v in values):
        return _is_one_of_dates(timestamps(s if dates is None else dates), values)
    # As objects, because in a list with a decimal, pandas makes 2**53 of 2**53 + 1.
    exact = s.isin(pd.Series(values, dtype=object).to_numpy())
    names = [name_of(v) for v in values if not _is_gap(v)]
    return (exact | categories(s).isin(names)).to_numpy(dtype=bool)


def _is_one_of_dates(when: pd.Series, values: list) -> np.ndarray:
    read = [(v, date_of(v)) for v in values if not isinstance(v, Number)]
    days = [d for v, d in read if d is not None and _is_day(v)]
    moments = [_on_clock_of(when, d) for v, d in read if d is not None and not _is_day(v)]
    day = when.dt.tz_localize(None).dt.normalize()  # as the clock on the wall said
    return (when.isin(moments) | day.isin(days)).to_numpy()


def custom(name: str, fn: Callable) -> Rule:
    """``fn`` takes one value and returns True when it is good. None and nan are not good, and a
    text is an error. Numeric answers must be 0 or 1."""
    return Rule(name, lambda df, c: [_is_good(fn(v)) for v in df[c]])


# ---- text ----


def length(low: int = 0, high=None) -> Rule:
    size = f"at least {low}" if high is None else f"{low} to {high}"
    return _text(
        f"has {size} characters", lambda t: len(t) >= low and (high is None or len(t) <= high)
    )


def contains(words, how: str = "any", ignore_case: bool = True) -> Rule:
    """The text contains any (or all) of the given pieces of text."""
    return _pieces(words, how, ignore_case, True)


def excludes(words, ignore_case: bool = True) -> Rule:
    """The text contains none of the given pieces of text."""
    return _pieces(words, "any", ignore_case, False)


def _pieces(words, how, ignore_case, want) -> Rule:
    join = _joiner(how)
    fold = str.casefold if ignore_case else str
    parts = [fold(w) for w in _list(words)]
    some = f"{how} of " if len(parts) > 1 else ""
    name = f"contains {some}{_show(words)}" if want else f"does not contain {_show(words)}"
    return _text(name, lambda t: join(w in fold(t) for w in parts) == want)


def has_words(words, how: str = "any", ignore_case: bool = True) -> Rule:
    """Like ``contains``, but matches whole words only."""
    return _words(words, how, ignore_case, True)


def no_words(words, ignore_case: bool = True) -> Rule:
    """None of the words appear as whole words. Suits banned-word lists."""
    return _words(words, "any", ignore_case, False)


def _words(words, how, ignore_case, want) -> Rule:
    join = _joiner(how)
    tests = [_whole_word(w, ignore_case) for w in _list(words)]
    name = f"{'has' if want else 'does not have'} the word {_show(words)}"
    return _text(name, lambda t: join(p.search(t) for p in tests) == want)


def begins_with(prefix: str) -> Rule:
    return _text(f"begins with {prefix!r}", lambda t: t.startswith(prefix))


def ends_with(suffix: str) -> Rule:
    return _text(f"ends with {suffix!r}", lambda t: t.endswith(suffix))


def matches(pattern: str, whole: bool = False) -> Rule:
    p = re.compile(pattern)
    return _text(f"matches {pattern}", p.fullmatch if whole else p.search)


def has_link() -> Rule:
    return _text("contains a link", re.compile(LINK).search)


# ---- against another column ----


def equals(other: str) -> Rule:
    """The value is exactly that of another column. A missing value there counts as different, and
    so does 0.1 when one of them is stored with 32 bits."""
    return _pairs(f"equals {other}", other, _is_same)


def _is_same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):  # as files of Parquet hold a list
        return np.array_equal(a, b)
    return not _is_gap(b) and bool(a == b)


def _items(group) -> list:
    """What a row of another column lists. A single value is a list of one, and a gap an empty
    one, however it is written."""
    if not isinstance(group, (list, tuple, set, np.ndarray)):
        group = [group]
    return [v for v in group if not _is_gap(v)]


def in_column(other: str) -> Rule:
    """The value is in the list that another column holds for the same row. Nothing is in a list
    that is missing."""
    return _item(other, True)


def not_in_column(other: str) -> Rule:
    return _item(other, False)


def _item(other: str, want: bool) -> Rule:
    def one(value, group):
        return any(_is_same(value, v) for v in _items(group)) == want

    return _pairs(f"is {'' if want else 'not '}in {other}", other, one)


def has_words_from(other: str, how: str = "any") -> Rule:
    """The text has any (or all) of the words that another column lists for the same row."""
    return _listed(other, how, True)


def no_words_from(other: str) -> Rule:
    return _listed(other, "any", False)


def _listed(other, how, want) -> Rule:
    join = _joiner(how)

    def one(text, words):
        found = (_whole_word(name_of(w)).search(name_of(text)) for w in _items(words))
        return join(found) == want

    start = f"has {how}" if want else "does not have any"
    return _pairs(f"{start} of the words in {other}", other, one)


# ---- structured text ----


def _json(t, exact: bool = False) -> tuple:
    """(whether it is JSON, what it holds). Python also reads NaN and Infinity, which JSON lacks.

    exact: keep all digits of a number. As a float, 1e400 and 2e400 are both infinite
    """
    how = dict(parse_int=_number, parse_float=_number) if exact else {}
    try:
        return True, json.loads(t, parse_constant=_no_json, **how)
    except (ValueError, RecursionError):
        return False, None


def _number(t: str):
    try:
        return Decimal(t)
    except ArithmeticError:  # with an exponent beyond all bounds. Then it has to be written alike
        return t


def _no_json(name: str):
    raise ValueError(f"{name} is no JSON")


def is_json() -> Rule:
    return _text("is valid JSON", lambda t: _json(t)[0])


def json_equals(other: str) -> Rule:
    """Both columns hold the same JSON, whatever the key order or spacing. 1 and 1.0 are the same
    number, and true is none."""

    def same(a, b):
        (ok, x), (ok2, y) = (_json(str(t), exact=True) for t in (a, b))
        return ok and ok2 and _same_json(x, y)

    return _pairs(f"is the same JSON as {other}", other, same)


def _same_json(one, other) -> bool:
    """Whether two texts say the same, after Python has read them. To it, True is 1."""
    left = [(one, other)]
    while left:
        a, b = left.pop()
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            left += [(v, b[k]) for k, v in a.items()]
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            left += zip(a, b)
        elif isinstance(a, (dict, list)) or isinstance(a, bool) != isinstance(b, bool) or a != b:
            return False
    return True


_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def has_json_keys(schema: dict, exact: bool = False) -> Rule:
    """The text is a JSON object with these keys and types.

    For example {"id": "integer", "tags": "array"}.
    """
    bad = [t for t in schema.values() if t not in _TYPES]
    if bad:
        raise ValueError(f"Unknown types {bad}; choose from {sorted(_TYPES)}")

    def fits(value, wanted):
        # In Python True is an int; in JSON it is not a number.
        return isinstance(value, _TYPES[wanted]) and (
            wanted == "boolean" or not isinstance(value, bool)
        )

    def good(t):
        ok, x = _json(t)
        if not ok or not isinstance(x, dict) or exact and set(x) != set(schema):
            return False
        return all(k in x and fits(x[k], wanted) for k, wanted in schema.items())

    return _text(f"has the JSON keys {_show(list(schema))}", good)


def is_python() -> Rule:
    def good(t):
        try:
            ast.parse(t)
            return True
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return False

    return _text("is valid Python", good)


def is_sql(dialect=None) -> Rule:
    """Needs sqlglot."""
    import sqlglot

    # sqlglot reads a bare word as an expression; a query must be a statement.
    fragments = (sqlglot.exp.Command, sqlglot.exp.Column, sqlglot.exp.Alias)

    def good(t):
        try:
            found = sqlglot.parse(t, dialect=dialect)
        except sqlglot.errors.SqlglotError:
            return False
        return bool(found) and all(q is not None and not isinstance(q, fragments) for q in found)

    return _text("is valid SQL", good)


# ---- using rules ----


def apply(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """One True/False/NA column per rule, for example to look up the rows that broke one.

    rules: {column: a rule, or a list of them}
    """
    return judge(df, listed(rules))


class Listed(NamedTuple):
    """A rule for a column, under a name that no other has."""

    name: str
    column: Any
    rule: Rule


def listed(rules: dict) -> List[Listed]:
    """What ``apply`` takes, as one list."""
    if not isinstance(rules, dict):
        raise TypeError('Say which column each rule is for: {"age": [rules.in_range(0, 120)]}')
    pairs = [(column, rule) for column, group in rules.items() for rule in _as_list(group)]
    names = numbered([f"{column} {rule.name}" for column, rule in pairs])
    return [Listed(name, *pair) for name, pair in zip(names, pairs)]


def _as_list(rules) -> list:
    alone = isinstance(rules, (Rule, str, dict)) or not isinstance(rules, Iterable)
    found = [rules] if alone else list(rules)
    for rule in found:
        if not isinstance(rule, Rule):
            raise TypeError(f"{rule!r} is not a rule. Use the functions in validmetrics.rules")
    return found


def judge(df: pd.DataFrame, rules: List[Listed]) -> pd.DataFrame:
    """One True/False/NA column per rule."""
    lost = [r.column for r in rules if r.column not in df.columns]
    if lost:
        raise lacking("column", f"Columns not found: {list(dict.fromkeys(lost))}")
    df = without_sparse(df)
    return pd.DataFrame({r.name: _judged(df, r) for r in rules}, index=df.index)


def _judged(df: pd.DataFrame, r: Listed) -> pd.Series:
    try:
        return r.rule(df, r.column)
    except Exception as e:  # one of your own can raise anything, and which one was it?
        raise ValueError(f'The rule "{r.name}" failed with {type(e).__name__}: {e}') from e


def broken(value, rules) -> list:
    """Names of the rules that one value breaks. Use it to guard a single answer before it goes out:

    problems = r.broken(answer, [r.length(1, 2000), r.no_words(banned)])
    """
    df = pd.DataFrame({"value": pd.Series([value], dtype=object)})
    judged = [(rule.name, rule(df, "value").iloc[0]) for rule in _as_list(rules)]
    return [name for name, good in judged if good is not pd.NA and not good]
