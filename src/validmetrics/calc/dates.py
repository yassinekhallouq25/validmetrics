"""Dates, whether a column holds them as dates, strings or numbers."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd
from pandas.api import types as pt

from ..wording import numbered
from .placeholders import can_be_a_gap
from .values import finite, numbers, strings, with_places

# 2024-03-01, 01/03/2024, 3.1.2024 and the like, maybe with a time behind it.
_DAY, _TIME = r"([0-2]?\d|3[01])", r"((?:[T\s].*)?)"
_YEAR_FIRST = rf"\s*(\d{{4}})[-/.]{_DAY}[-/.]{_DAY}{_TIME}"
_YEAR_LAST = rf"\s*{_DAY}[-/.]{_DAY}[-/.](\d{{4}}){_TIME}"
_DATE = re.compile(f"{_YEAR_FIRST}|{_YEAR_LAST}", re.S)
# 2:30 PM, as hour, minutes with seconds, their parts, and the half of the day.
_HALF_DAY = re.compile(r"\b(1[0-2]|0?[1-9])((?::\d\d){0,2})(\.\d+)?\s*([ap])\.?m\b\.?", re.I)
_ZONE = re.compile(r":\d\d(?:\.\d+)?\s*(?:Z|UTC|GMT|[+-]\d\d(?::?\d\d)?)\s*$")
_LAST_DAY = 3e7  # a larger number is no day such as 20240301, but the time since 1970
DAY = pd.Timedelta("1D")
# What programs write when there is no date, as year, month and day in one number. The years of the
# others were never meant.
_NO_DATE = (17530101, 18991230, 18991231, 19000101, 19691231, 19700101, 20991231)
_NO_YEAR = (0, 1, 2999, 9999)


def holds_dates(s: pd.Series) -> bool:
    """Whether the strings of a column are dates, apart from a few that are not."""
    t = strings(s.dropna().head(2000))
    t = t[~can_be_a_gap(t)]
    return len(t) > 0 and float(t.str.fullmatch(_DATE).mean()) >= 0.9


def holds_days(s: pd.Series) -> bool:
    """Whether the numbers of a column are days such as 20240301, apart from a few that are not and
    from what stands for no date, such as 0 and 99991231. Data warehouses often keep dates so."""
    if not pt.is_numeric_dtype(s) or pt.is_bool_dtype(s):
        return False
    v = finite(s)
    if not len(v) or not 19000101 <= np.median(v) <= 21001231:
        return False
    v = np.unique(v)
    year, month, day = _taken_apart(v)
    last = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    real = (v % 1 == 0) & (1900 <= year) & (year <= 2100) & (1 <= month) & (month <= 12)
    real &= (1 <= day) & (day <= last[np.clip(month, 1, 12).astype(int) - 1])
    known = real[~np.isin(v, _NO_DATE) & ~np.isin(year, _NO_YEAR) & (v > 0)]
    return len(known) > 0 and bool(known.mean() >= 0.9)


def _taken_apart(v: np.ndarray) -> tuple:
    """(year, month, day) of numbers such as 20240301."""
    return v // 10000, v // 100 % 100, v % 100


def timestamps(s: pd.Series) -> pd.Series:
    """The dates as pandas knows them, and NaT for what can't be read.

    They always have a time zone, so that dates from two places compare as they should: their own,
    or UTC when nothing says which.
    """
    if pt.is_datetime64_any_dtype(s):
        when = s
    elif pt.is_numeric_dtype(s):
        when = _from_numbers(s)
    else:
        t = _year_first(strings(with_places(s)).str.strip())
        t = t.str.replace(_HALF_DAY, _of_24_hours, regex=True)
        when = from_iso(t, errors="coerce")
        if when.notna().mean() < 0.5:  # such as "1 March 2024"
            when = pd.to_datetime(t, errors="coerce", utc=True)
        when = when.reindex(range(len(s))).set_axis(s.index)
    return when.dt.tz_localize("UTC") if when.dt.tz is None else when


def from_iso(t: pd.Series, errors: str = "raise") -> pd.Series:
    """Texts that start with the year as dates in UTC. Some can have a time, or parts of a second,
    and others not."""
    mixed = {} if pd.__version__.startswith("1.") else {"format": "ISO8601"}
    return pd.to_datetime(t, errors=errors, utc=True, **mixed)


def date_of(v: Any) -> Optional[pd.Timestamp]:
    """One date, or a text with one such as 31/01/2026. None for anything else."""
    if isinstance(v, str):
        t = pd.Series([v])
        v = _year_first(t)[0] if holds_dates(t) else None
    try:
        return None if v is None else pd.Timestamp(v)
    except (TypeError, ValueError):
        return None


def batch_dates(
    s: pd.Series, at=None, every: Optional[pd.Timedelta] = None, *, history: bool = False
) -> tuple:
    """(the newest date of a batch, how many of its rows are dated in the future).

    at:    the date the batch is for. That can be the first day of its period as well as the last
    every: how long a period is. When nobody says so, only a date after today is in the future

    The future starts a day later than it could, because clocks differ, and a date without a time
    zone can be from anywhere. Where all dates tell their zone, one period is enough: in a batch of
    an hour, a row from the evening would make the next batches look old.
    """
    dates, end, later = timestamps(s), pd.Timestamp.now(tz="UTC"), DAY
    if every is not None and tells_zone(s) and (at is None or pd.Timestamp(at).tzinfo is not None):
        later = min(DAY, every)
    if at is not None:
        end = max(utc(at), end) if every is None else utc(at) + every
    future = dates > end + later
    # Grace applies to the warning only. A row from the next period must not
    # advance the stored date or make the next on-time batch look stale.
    usable = ~future
    if history:
        usable = dates < end if every is not None and at is not None else dates <= end
    return dates[usable].max(), int(future.sum())


def tells_zone(s: pd.Series) -> bool:
    """Whether these dates can be compared with a clock. The seconds since 1970 can, and a day such
    as 20240301 can't."""
    if pt.is_datetime64_any_dtype(s):
        return s.dt.tz is not None
    if pt.is_numeric_dtype(s):
        return not holds_days(s) and np.nanmax(np.abs(numbers(s)), initial=0) >= _LAST_DAY
    t = strings(s.dropna().head(2000))
    return len(t) > 0 and bool(t.str.contains(_ZONE).all())


def written(when: pd.Timestamp, every: Optional[pd.Timedelta]) -> str:
    """The date of a batch, with the time when they come more often than once a day."""
    often = every is not None and every < DAY
    return when.strftime("%d %b %Y %H:%M" if often else "%d %b %Y")


def utc(when) -> pd.Timestamp:
    """One date, with a time zone. Without one it counts as UTC."""
    when = pd.Timestamp(when)
    return when.tz_localize("UTC") if when.tzinfo is None else when


def length_of_time(text) -> pd.Timedelta:
    """Such as "7D" or "12h". A number alone is none: to pandas, 7 is that many nanoseconds."""
    alone = isinstance(text, (int, float)) or re.fullmatch(r"[\s\d.]*", str(text))
    try:
        length = None if alone else pd.Timedelta(text)
    except ValueError:
        length = None
    if length is None or not length > pd.Timedelta(0):
        raise ValueError(f'every must be a length of time, such as "7D" or "12h", not {text!r}')
    return length


def on_one_clock(columns: dict) -> dict:
    """The dates of several columns, all in the time zone of the first."""
    out = {name: timestamps(s) for name, s in columns.items()}
    zone = next((when.dt.tz for when in out.values()), None)
    return {name: when.dt.tz_convert(zone) for name, when in out.items()}


def seconds(s: pd.Series) -> pd.Series:
    """The dates as numbers that grow with time, and NaN for what can't be read."""
    when = timestamps(s).dt.tz_convert("UTC")
    return (when - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()


def meant(s: pd.Series) -> pd.Series:
    """The same without the dates that only stand for a gap, such as 9999-12-31. ``HiddenMissing``
    tells about those."""
    return seconds(s).where(~stand_ins(calendar(s))[1])


def _from_numbers(s: pd.Series) -> pd.Series:
    """Years, days such as 20240301, or the time that has passed since 1970."""
    v = pd.Series(numbers(s), index=s.index)
    most = v.abs().max()
    for limit, form in ((3000, "%Y"), (_LAST_DAY, "%Y%m%d")):
        if most < limit or form == "%Y%m%d" and holds_days(s):
            return pd.to_datetime(v.map("{:.0f}".format), format=form, errors="coerce")
    unit = next((u for limit, u in ((1e11, "s"), (1e14, "ms"), (1e17, "us")) if most < limit), "ns")
    if s.dtype.kind in "iu":  # a float has no room for the last nanoseconds
        there = s.notna() & (v < 2.0**63)
        whole = pd.Series(s[there].to_numpy(dtype="int64"), index=np.flatnonzero(there))
        when = pd.to_datetime(whole, unit=unit, errors="coerce")
        return when.reindex(range(len(s))).set_axis(s.index)
    return pd.to_datetime(v, unit=unit, errors="coerce")


def _order(t: pd.Series) -> tuple:
    """Where the year, month and day are among the groups of a string that ends with the year.

    Only a day can be above 12. When nothing tells, the day comes first, but not beside a time such
    as 2:30 PM. Most who write that put the month first.
    """
    month_first = _month_first(t)
    if month_first is None:
        two = t.str.extract(rf"^{_YEAR_LAST}", flags=re.S)
        nothing_tells = not (two[[0, 1]].astype(float) > 12).any(axis=None)
        month_first = nothing_tells and any(map(_HALF_DAY.search, two[3].dropna()))
    return (2, 0, 1) if month_first else (2, 1, 0)


def _year_first(t: pd.Series, order: Optional[tuple] = None) -> pd.Series:
    """01/03/2024 becomes 2024-03-01. Other strings stay as they are. ``order`` is as in ``_order``,
    when it is known from elsewhere."""
    order = order or _order(t)

    def turned(m):
        year, month, day = (m.group(k + 1) for k in order)
        return f"{year}-{month:0>2}-{day:0>2}{m.group(4)}"

    return t.str.replace(re.compile(f"^{_YEAR_LAST}$", re.S), turned, regex=True)


def _of_24_hours(m) -> str:
    """2:30 PM becomes 14:30."""
    hour, more, part, half = m.groups()
    hour = int(hour) % 12 + (12 if half in "pP" else 0)
    return f"{hour:02d}{more or ':00'}{part or ''}"


def _month_first(t: pd.Series) -> Optional[bool]:
    """Whether 01/03/2024 is 3 January in this column. None when nothing in it tells."""
    two = t.str.extract(rf"^{_YEAR_LAST}", flags=re.S)[[0, 1]].astype(float)
    first, second = ((two[k] > 12).any() for k in (0, 1))
    return None if first == second else bool(second)


def read_alike(a: pd.Series, b: pd.Series) -> tuple:
    """Two columns of dates, where one alone can't tell the day from the month and the other can.

    12 days of April, written as 04/01/2024 and so on, look like the 4th of 12 months. When the
    other column has 01/31/2024, both are returned with the year first. Otherwise, both are None.
    """
    if any(pt.is_numeric_dtype(s) or pt.is_datetime64_any_dtype(s) for s in (a, b)):
        return None, None
    if not (holds_dates(a) and holds_dates(b)):
        return None, None
    texts = [strings(with_places(s)) for s in (a, b)]
    told = [_month_first(t) for t in texts]
    if (told[0] is None) == (told[1] is None):
        return None, None
    order = _order(texts[told[0] is None])  # of the one that tells
    if order == _order(texts[told[0] is not None]):
        return None, None
    out = []
    for s, t in zip((a, b), texts):
        turned = _year_first(t, order).reindex(range(len(s))).set_axis(s.index)
        out.append(s.astype(object).where(turned.isna(), turned))
    return tuple(out)


def first_and_last(s: pd.Series) -> tuple:
    """The first and last date of a column as strings, with the time when it matters."""
    when = timestamps(s).dropna()
    if not len(when):
        return None, None
    size = 10 if (when == when.dt.normalize()).all() else 16  # 2024-03-01 or 2024-03-01 09:30
    return tuple(t.isoformat(sep=" ")[:size] for t in (when.min(), when.max()))


def along(when: pd.Series, first: pd.Timestamp, last: pd.Timestamp) -> np.ndarray:
    """Where each date lies between the first one, which is 0, and the last one, which is 1."""
    if last.year - first.year < 290:
        return ((when - first) / (last - first)).to_numpy(dtype=float)
    a, b = first.timestamp(), last.timestamp()  # pandas can't always subtract dates so far apart
    return (seconds(when).to_numpy() - a) / (b - a)


def names_of_periods(first: pd.Timestamp, last: pd.Timestamp, periods: int) -> list:
    """How to write the start of each of so many equal periods: short, and no two of them alike."""
    # Python has room for any number of years, and unlike pandas it never rounds to whole seconds.
    a, b = (t.tz_convert("UTC").to_pydatetime(warn=False) for t in (first, last))
    starts = [(a + (b - a) * k / periods).astimezone(first.tzinfo) for k in range(periods)]
    days, form = (b - a) / timedelta(days=periods), "%d %b %H:%M"
    if days >= 60:
        form = "%b %Y"
    elif days >= 1:
        form = "%d %b" if first.year == last.year else "%d %b %Y"
    names = [t.strftime(form) for t in starts]
    if len({*names}) < periods:  # such as 02:00, which comes twice on a day in October
        names = [t.strftime(f"{form} %z") for t in starts]
    for unit in ("seconds", "milliseconds", "microseconds"):
        if len({*names}) < periods:
            names = [f"{t:%d %b} {t.time().isoformat(unit)}" for t in starts]
    return numbered(names)


def names_of_dates(dates: list) -> list:
    """How to write each of these dates: short, and no two different ones alike. They have a year
    when they span one, because the same day comes again then."""
    day = "%d %b %Y" if max(dates) - min(dates) >= timedelta(days=365) else "%d %b"
    names: list = []
    for more in ("", " %H:%M", " %H:%M:%S", " %H:%M:%S.%f", " %H:%M:%S.%f %z"):
        names = [when.strftime(day + more) for when in dates]
        if len({*names}) == len({*zip(names, dates)}):
            break
    return names


# ---- dates that can't be right, also those that pandas has no room for ----


def calendar(s: pd.Series) -> tuple:
    """(year, month, day) of every row as numbers, NaN where there is no date."""
    if pt.is_datetime64_any_dtype(s):
        return tuple(v.to_numpy(dtype=float) for v in (s.dt.year, s.dt.month, s.dt.day))
    if pt.is_numeric_dtype(s):
        v = numbers(s) if holds_days(s) else np.full(len(s), np.nan)
        return _taken_apart(np.where(v >= 0, v, np.nan))
    found = _year_first(strings(with_places(s))).str.extract(rf"^{_YEAR_FIRST}$", flags=re.S)
    found = found.reindex(range(len(s)))
    return tuple(found[k].to_numpy(dtype=float) for k in range(3))


def day_numbers(days: tuple) -> np.ndarray:
    """One number per date, such as 20240301, and NaN where there is none. ``days`` is what
    ``calendar`` found."""
    year, month, day = days
    return year * 10000 + month * 100 + day


def in_years(year: np.ndarray, month: np.ndarray, day: np.ndarray) -> np.ndarray:
    """One number per date: the year, and how much of it has passed."""
    return year + (month - 1) / 12 + (day - 1) / 372


def written_date(v: np.ndarray, days: tuple, one: float) -> str:
    """The date behind one of the numbers of ``in_years``. ``days`` is what ``calendar`` found."""
    at = int(np.nanargmin(np.abs(v - one)))
    year, month, day = (int(k[at]) for k in days)
    return f"{year:04d}-{month:02d}-{day:02d}"


def stand_ins(days: tuple) -> tuple:
    """(dates that can stand for a gap, those of them that can be nothing else), as True and False
    for each row. ``days`` is what ``calendar`` found.

    A date such as 1900-01-01 has to be far away from all others of the column, or far more common
    than those around it. It is sure when several rows have it, and it is ten times as far away as
    the others are from each other. So are dates that never were, such as 0000-00-00.
    """
    code, when = day_numbers(days), in_years(*days)
    sure = np.isin(days[0], _NO_YEAR)
    can = sure.copy()
    rest = when[np.isfinite(when) & ~sure & ~np.isin(code, _NO_DATE)]
    if len(rest) < 5:
        return can, sure
    known, rows = np.unique(rest, return_counts=True)
    steps = np.diff(known)
    apart = max(1.0, 2 * np.quantile(steps, 0.95)) if len(steps) else 1.0  # in years, as is all
    span = max(1.0, known[-1] - known[0])
    for c in _NO_DATE:
        hit = code == c
        if hit.any():
            at, size = when[hit][0], hit.sum()
            away = max(known[0] - at, at - known[-1])
            around = max(rows[np.abs(known - at) < 2], default=0)
            if away > apart or size >= 5 and size > 10 * around:
                can |= hit
            if away > 10 * span and size >= 3:
                sure |= hit
    return can, sure
