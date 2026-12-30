"""Did a batch arrive as it should? Its size and its dates, against those of earlier batches.

A broken pipeline often sends too little, or the same file again. Every value in it can still look
fine, so no other check would notice.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..calc.dates import DAY, batch_dates, length_of_time, utc, written
from ..core import FAIL, WARN, Check, Condition, Measured, Shown, gt, gte, lte
from ..display import blocks as B
from ..errors import NotApplicable, Unavailable
from ..wording import fmt_value, plural

ENOUGH = 3  # earlier batches, to know what is usual
FEW = 100  # rows. Below that, no other check can say much


class BatchCheck(Check):
    """About a batch as a whole. A failure is no matter of chance, so an alert doesn't wait."""

    group = "Batch"
    compares = False
    certain = True


class BatchSize(BatchCheck):
    name = "Batch size"
    aka = "row count, volume, number of rows, empty batch"
    weight = 10
    question = "Is this batch as big as the ones before?"
    advice = (
        "Look at the job that makes the batch before you read anything else here. A filter, a "
        "join or a file that came only in part are the usual reasons."
    )
    labels = {
        "rows": ("Rows", "int"),
        "share_of_usual": ("Size compared with the usual batch", "pct"),
        "usual_rows": ("Rows of the usual batch", "int"),
    }

    def __init__(self, earlier: Sequence[int] = ()):
        """earlier: the number of rows of earlier batches. ``Monitor`` fills them in."""
        super().__init__()
        self.earlier = [int(n) for n in earlier]

    def measure(self, ctx):
        rows, known = len(ctx.current), [n for n in self.earlier if n > 0]
        middle = float(np.median(known)) if len(known) >= ENOUGH else None
        metrics = {
            "rows": rows,
            "share_of_usual": None if middle is None else rows / middle,
            "usual_rows": middle,
        }
        why = f"fewer than {ENOUGH} earlier batches are known"
        shares = [n / middle for n in known] if middle else []
        return Measured(
            metrics,
            no_value={"share_of_usual": why, "usual_rows": why},
            known=known,
            shares=shares,
        )

    def default_conditions(self, found):
        if not found.metrics["rows"]:
            return [Condition("rows", gte(1), FAIL)]
        if not found.shares:
            return [Condition("rows", gte(FEW), WARN)]
        # Sizes that came before are fine, such as those of a weekend.
        low, high = min(found.shares), max(found.shares)
        return [
            Condition("share_of_usual", gte(_round(min(0.5, 0.8 * low))), WARN),
            Condition("share_of_usual", gte(_round(min(0.2, 0.5 * low))), FAIL),
            Condition("share_of_usual", lte(_round(max(2, 1.25 * high))), WARN),
        ]

    def show(self, found):
        rows, share = found.metrics["rows"], found.metrics["share_of_usual"]
        if not rows:
            return Shown("The batch is empty.")
        said = f"{plural(rows, 'row')}."
        if share is None:
            return Shown([said, "There are too few earlier batches to say what is usual."])
        usual = fmt_value(found.metrics["usual_rows"], "int")
        said = f"{plural(rows, 'row')}, which is {fmt_value(share, 'pct')} of the usual {usual}."
        points = [[i, n] for i, n in enumerate([*found.known, rows])]
        ago = range(len(found.known), 0, -1)
        chart = B.line(
            "Rows of each batch",
            [{"role": "current", "points": points, "name": "Rows"}],
            y_fmt="int",
            x_labels=[*(f"{n} ago" for n in ago), "This one"],
        )
        return Shown(said, [chart])


class BatchDates(BatchCheck):
    name = "Batch dates"
    aka = "freshness, stale data, late data, missing batch"
    weight = 9
    question = "Does this batch go on where the last one ended?"
    advice = (
        "Look at the job that makes the batch. It may have sent an old file again, or left one out."
    )
    requires = ("datetime",)
    labels = {
        "since_last": ("Time since the last batch, in periods", "num"),
        "behind": ("Age of the newest row, in periods", "num"),
        "future_rows": ("Future-dated rows", "int"),
    }

    def __init__(self, previous=None, every=None, at=None):
        """previous: the newest date of the batch before
        every:    how often a batch comes, such as "7D"
        at:       the date this batch is for, such as the first or the last day of its period

        ``Monitor`` fills in all of them.
        """
        super().__init__()
        self.previous, self.at = previous, at
        self.every = None if every is None else length_of_time(every)

    def measure(self, ctx):
        newest, future = batch_dates(ctx.current.df[ctx.current.datetime], self.at, self.every)
        if not future and self.previous is None and (self.at is None or self.every is None):
            raise NotApplicable("Needs an earlier batch to compare with")
        if pd.isna(newest) and future:
            return Measured({"future_rows": future}, newest=None)
        if pd.isna(newest):
            raise Unavailable("No row has a date")
        period = DAY if self.every is None else self.every
        last = None if self.previous is None else utc(self.previous)
        at = None if self.at is None or self.every is None else utc(self.at)
        metrics = {
            "since_last": None if last is None else (newest - last) / period,
            "behind": None if at is None else (at - newest) / period,
            "future_rows": future,
        }
        no_value = {
            "since_last": "no earlier batch is known",
            "behind": "nothing says which date this batch is for",
        }
        return Measured(metrics, no_value=no_value, newest=newest, last=last)

    def default_conditions(self, found):
        if found.newest is None:
            return [Condition("future_rows", lte(0), FAIL)]
        limits = [Condition("since_last", gt(0), FAIL)]
        if self.every is not None:
            limits += [
                Condition("since_last", lte(1.5), WARN),
                Condition("behind", lte(1), WARN),
                Condition("behind", lte(2), FAIL),
            ]
        return [*limits, Condition("future_rows", lte(0), WARN)]

    def show(self, found):
        future = found.metrics["future_rows"]
        note = f"Left out: {plural(future, 'row')} with a date in the future."
        if found.newest is None:
            return Shown(f"{note} There is no other date.")
        since = found.metrics["since_last"]
        said = [f"The newest row is from {written(found.newest, self.every)}."]
        if future:
            said.append(note)
        if since is not None and since <= 0:
            last = written(found.last, self.every)
            said.append(f"The batch before went up to {last}, so nothing here is new.")
        elif since is not None and self.every is not None and since > 1.5:
            last = written(found.last, self.every)
            behind = found.metrics["behind"]
            if behind is not None and behind <= -1:
                said.append(
                    f"The batch before ended on {last}. The newest row is ahead of this "
                    "batch period. Check the timestamp and time zone."
                )
            else:
                said.append(f"The batch before ended on {last}. One may be missing between.")
        return Shown(said)


def _round(share: float) -> float:
    return float(f"{share:.2g}")


CHECKS = [BatchSize, BatchDates]

__all__ = [c.__name__ for c in CHECKS]
