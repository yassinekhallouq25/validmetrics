"""Data quality: dates that are missing, or that can't have happened yet."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd

from ...calc.dates import length_of_time, meant, seconds, timestamps
from ...calc.kinds import DATE
from ...core import WARN, Condition, Measured, Shown, eq
from ...display import blocks as B
from ...display.examples import Rows
from ...errors import Unavailable
from ...wording import lasting, plural, says, some
from ..shared.timeline import timeline
from .base import DataCheck, with_role

HOUR, DAY = 3600.0, 86400.0
_DAY = pd.Timedelta(days=1)


class DateGaps(DataCheck):
    """Without a setting, it learns from the dates how long a usual pause is. When you know how
    often a row has to come, say it: ``DateGaps(every="1D")``."""

    name = "Gaps in time"
    aka = "missing days, missing periods, incomplete history"
    question = "Are there days or weeks without any row?"
    advice = (
        "Find out whether nothing happened then, or whether these rows got lost on the way. If "
        "they are lost, load them again before you train or score. Where day and month changed "
        "places, read the file again and say which one comes first, such as with dayfirst=True."
    )
    requires = ("datetime",)
    labels = {
        "date_gaps": ("Stretches without a row", "int"),
        "longest_gap": ("Longest stretch without a row, in days", "num"),
        "swapped_dates": ("Rows where day and month seem to have changed places", "int"),
    }
    ROOM = 1.5  # times ``every``, because no job starts on the second
    TIMES = 3  # as long as nearly all pauses is still usual, such as a weekend with a holiday

    def __init__(self, every: Optional[str] = None):
        super().__init__()
        self.every = every
        self._step = None if every is None else length_of_time(every).total_seconds()

    def default_conditions(self, found):
        return [Condition(k, eq(0), WARN) for k in ("date_gaps", "swapped_dates")]

    def measure(self, ctx):
        dates = timestamps(ctx.current.df[ctx.current.datetime]).dropna()
        chart = timeline({"current": dates}) if len(dates) else None
        swapped = _swapped(dates.dt.tz_localize(None))
        if self._step:
            return self._too_late(dates, swapped, chart)
        # Days are those of the calendar where the data are from.
        when = seconds(dates.dt.tz_localize(None))
        when = np.unique(when[np.isfinite(when)])
        if len(when) < 50:
            raise Unavailable("Needs at least 50 different dates")
        unit = DAY if when[-1] - when[0] >= 20 * DAY else HOUR
        used = np.unique(np.floor(when / unit))
        if len(used) < 2:
            raise Unavailable("All rows are from the same hour")
        empty = np.diff(used) - 1
        steps = np.diff(when)
        # How long a pause between random dates gets by chance, without the longest ones.
        mean = np.sort(steps)[: max(1, int(0.99 * len(steps)))].mean()
        chance = mean * np.log(len(steps) / 0.001) / unit
        usual = self.TIMES * np.quantile(empty, 0.98)
        long = np.flatnonzero(empty > max(2.0, usual, chance))
        gaps = [(used[i] + 1, used[i + 1] - 1) for i in long]
        gaps.sort(key=lambda g: g[0] - g[1])
        longest = float(empty.max()) * unit / DAY
        return Measured(
            {"date_gaps": len(gaps), "longest_gap": longest, "swapped_dates": swapped},
            gaps=gaps,
            hours=unit == HOUR,
            chart=chart,
        )

    def _too_late(self, dates: pd.Series, swapped: int, chart: Optional[dict]) -> Measured:
        """The pauses that are longer than ``ROOM`` times what you said."""
        if dates.nunique() < 2:
            raise Unavailable("Needs at least two different dates")
        when = dates.drop_duplicates().sort_values()
        pause = when.diff().dt.total_seconds().to_numpy()
        ends = np.flatnonzero(pause > self.ROOM * self._step)
        ends = ends[np.argsort(-pause[ends], kind="stable")]
        late = [(when.iloc[i - 1], when.iloc[i], pause[i] / DAY) for i in ends]
        longest = float(np.nanmax(pause)) / DAY
        metrics = {"date_gaps": len(late), "longest_gap": longest, "swapped_dates": swapped}
        return Measured(metrics, late=late, longest=lasting(longest * DAY), chart=chart)

    def _show_late(self, late: list, longest: str) -> Shown:
        most = f"{lasting(self.ROOM * self._step)}, {self.ROOM} times {self.every}"
        if not late:
            said = f"The longest pause between two dates is {longest}."
            return Shown(f"{said} Up to {most}, counts as on time.")
        rows = [[f"{a:%Y-%m-%d %H:%M}", f"{b:%Y-%m-%d %H:%M}", days] for a, b, days in late]
        first, last, _ = rows[0]
        are = "is" if len(rows) == 1 else "are"
        summary = f"{plural(len(rows), 'pause')} {are} longer than {most}."
        summary += f" The longest is {longest}, from {first} to {last}."
        head = [("Row before", "str"), ("Next row", "str"), ("Days between", "num")]
        return Shown(summary, [B.table("Pauses that are too long", head, rows, limit=20)])

    def show(self, found):
        shown = self._show_late(found.late, found.longest) if self._step else self._show_gaps(found)
        shown.blocks = [*filter(None, [found.chart]), *shown.blocks]
        n = found.metrics["swapped_dates"]
        if not n:
            return shown
        said = shown.summary if found.metrics["date_gaps"] else ""
        many = f"Day and month seem to have changed places in {n:,} rows or more, because these "
        many += "dates lie outside the time of all others, and would lie inside it the other way."
        shown.summary = " ".join(filter(None, (many, said)))
        return shown

    def _show_gaps(self, found) -> Shown:
        if not found.gaps:
            return Shown("No unusual stretch without rows.")
        unit, form = (HOUR, "%Y-%m-%d %H:%M") if found.hours else (DAY, "%Y-%m-%d")

        def name(t):
            return pd.Timestamp(t * unit, unit="s").strftime(form)

        rows = [[name(a), name(b), int(b - a + 1)] for a, b in found.gaps]
        word = "hour" if found.hours else "day"
        first, last, size = rows[0]
        summary = f"No row is from {first} to {last}, which is {plural(size, word)}."
        if len(rows) > 1:
            summary = f"{len(rows)} stretches have no row. The longest is {first} to {last}."
        head = [("From", "str"), ("To", "str"), (f"Empty {word}s", "int")]
        return Shown(summary, [B.table("Stretches without a row", head, rows, limit=20)])


def _swapped(when: pd.Series) -> int:
    """How many dates were read with day and month in the wrong order. After the 12th of a month
    that is impossible, so those dates tell which time the data are from."""
    day, month = when.dt.day, when.dt.month
    sure, open_ = when[day > 12], when[(day <= 12) & (day != month)]
    if min(len(sure), len(open_)) < 50:
        return 0
    first, last = sure.min() - 31 * _DAY, sure.max() + 31 * _DAY
    outside = open_[(open_ < first) | (open_ > last)]
    parts = {"year": outside.dt.year, "month": outside.dt.day, "day": outside.dt.month}
    turned = pd.to_datetime(pd.DataFrame(parts))
    fits = ((turned >= first) & (turned <= last)).mean() if len(outside) else 0.0
    return len(outside) if len(outside) >= 0.1 * len(open_) and fits >= 0.95 else 0


class _Ahead(NamedTuple):
    column: Any
    rows: int
    last: str
    where: np.ndarray
    dates: int  # in the column
    planned: bool  # so many, or so evenly, that the column seems to be about the future too


class FutureDates(DataCheck):
    """A column where dates run on across today, such as when contracts end, is not judged.
    ``future_dates`` counts all of them, so a limit of yours on it holds for every column."""

    name = "Dates in the future"
    aka = "impossible dates, future timestamps"
    question = "Do a few dates lie in the future, in a column about the past?"
    advice = (
        "Look for typing errors and for days and months that changed places. A date that is "
        "planned belongs in a column of its own."
    )
    finds_rows = True
    labels = {
        "odd_future_dates": ("Dates in the future, in columns about the past", "int"),
        "future_dates": ("Dates in the future, in all columns", "int"),
        "future_columns": ("Columns with dates in the future", "int"),
    }
    FEW = 0.05  # of the dates. With more, the column is about the future too
    NEAR = 90 * DAY

    def default_conditions(self, found):
        return [Condition("odd_future_dates", eq(0), WARN)]

    def measure(self, ctx):
        ds, found = ctx.current, []
        dates = [c for c in ds.features if ctx.kinds[c] == DATE]
        columns = list(dict.fromkeys([*dates, *with_role(self, ds, "datetime")]))
        if not columns:
            raise Unavailable("Needs a column of dates")
        now = pd.Timestamp.now(tz="UTC").timestamp() + DAY  # a day more, because clocks differ
        for c in columns:
            v = meant(ds.df[c]).to_numpy(dtype=float)
            ahead, known = v > now, np.isfinite(v).sum()
            n = int(ahead.sum())
            if not n:
                continue
            planned = n > self.FEW * known or self._runs_on(v[np.isfinite(v)], now)
            last = timestamps(ds.df[c]).iloc[int(np.nanargmax(v))]
            found.append(_Ahead(c, n, last.strftime("%Y-%m-%d"), ahead, int(known), planned))
        found.sort(key=lambda a: (a.planned, -a.rows))
        odd = [a for a in found if not a.planned]
        yours = any(c.metric == "future_dates" for c in self._custom)
        cells = {a.column: a.where for a in (found if yours else odd)}
        return Measured(
            {
                "odd_future_dates": sum(a.rows for a in odd),
                "future_dates": sum(a.rows for a in found),
                "future_columns": len(found),
            },
            Rows.with_cells(len(ds), cells) if cells else None,
            columns=found,
        )

    def _runs_on(self, v: np.ndarray, now: float) -> bool:
        """Whether today is nothing special in this column."""
        after = ((v > now) & (v <= now + self.NEAR)).sum()
        before = ((v <= now) & (v > now - self.NEAR)).sum()
        return bool(after >= 0.2 * before and after >= 0.5 * (v > now).sum())

    def show(self, found):
        if not found.columns:
            return Shown("No date is in the future.")
        odd = [a for a in found.columns if not a.planned]
        planned = [a for a in found.columns if a.planned]
        summary = "No date is oddly in the future."
        if odd:
            n = found.metrics["odd_future_dates"]
            summary = f"{says(n, 'date', 'lie')} in the future, up to {odd[0].last} in "
            summary += f"{odd[0].column}."
            if len(odd) > 1:
                summary += f" Columns: {some([str(a.column) for a in odd])}."
        more = ""
        if planned:
            each = [f"{a.column} ({a.rows:,} of {a.dates:,} dates)" for a in planned]
            more = (
                f"Taken as planned, because there are many or they run on from today: {some(each)}."
            )
        notes = {
            str(a.column): [
                (f"{plural(a.rows, 'date')} in the future, up to {a.last}", not a.planned)
            ]
            for a in found.columns
        }
        return Shown([summary, more], notes=notes, rows="Rows with a date in the future")
