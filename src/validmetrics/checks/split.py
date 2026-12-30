"""Is a train/test split fair? Current is the test set, reference the training set."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..calc.dates import on_one_clock
from ..calc.kinds import DATE
from ..calc.rows import go_together, mixed_up, most_by_chance, near_copies, row_keys
from ..calc.values import as_str, is_number, with_places
from ..core import FAIL, WARN, Check, Condition, Measured, Shown, eq, gte, lte, no_more_than_chance
from ..display import blocks as B
from ..display.examples import Rows, marked, row_names
from ..errors import Unavailable
from ..wording import BY_CHANCE, fmt_value, in_points, not_counted, plural, says
from .shared.timeline import timeline


class SplitCheck(Check):
    """Compares a test set with the training set, row by row."""

    group = "Split"


class SampleSize(SplitCheck):
    name = "Sample size"
    aka = "datasets size comparison"
    question = "Is there enough data on both sides to trust the results?"
    advice = "Collect more rows, or read every score here as a rough estimate."
    labels = {
        "rows": ("Rows", "int"),
        "reference_size": ("Rows in the reference", "int"),
        "size_ratio": ("Size relative to the reference", "pct"),
        "error_margin": ("Uncertainty of a share measured on this data", "pct"),
    }

    def default_conditions(self, found):
        limits = [Condition("rows", gte(100), WARN), Condition("size_ratio", gte(0.01), WARN)]
        if "reference_size" in found.metrics:
            limits.append(Condition("reference_size", gte(100), WARN))
        return limits

    def measure(self, ctx):
        n = len(ctx.current)
        metrics = {
            "rows": n,
            "size_ratio": n / len(ctx.reference) if ctx.reference else None,
            "error_margin": float(1.96 * 0.5 / np.sqrt(n)),
        }
        if ctx.reference is not None:
            metrics["reference_size"] = len(ctx.reference)
        return Measured(metrics, no_value={"size_ratio": "there is no reference"})

    def show(self, found):
        rows, before = found.metrics["rows"], found.metrics.get("reference_size")
        return Shown(
            [
                f"With {plural(rows, 'independent row')}, a share such as accuracy is known to "
                f"within about {in_points(found.metrics['error_margin'])} either way (95% "
                "certain).",
                "" if before is None else f"The reference has {plural(before, 'row')}.",
            ]
        )


class RowOverlap(SplitCheck):
    name = "Row overlap"
    aka = "train test samples mix, data leakage"
    weight = 8
    question = "Do rows from the current data also appear in the reference?"
    advice = (
        "Remove the shared rows from one side. A model tested on rows it was trained on looks "
        "better than it is."
    )
    requires = ("reference",)
    finds_rows = True
    labels = {
        "overlap_share": ("Share of current rows also in the reference", "pct"),
        "overlap_rows": ("Shared rows", "int"),
        "near_overlap_share": ("Share of current rows nearly equal to one there", "pct"),
        "near_overlap_rows": ("Nearly equal rows", "int"),
    }
    MOST = 20000  # rows to look for nearly equal ones in

    def default_conditions(self, found):
        # What chance explains is only known roughly, so where some rows are equal anyway, a few
        # more say nothing.
        spare = 0.01 if found.metrics.get("chance.overlap_share") else 0
        return [
            Condition("overlap_share", no_more_than_chance(spare), WARN),
            Condition("overlap_share", no_more_than_chance(0.05), FAIL),
            Condition("near_overlap_share", no_more_than_chance(0.01), WARN),
        ]

    def measure(self, ctx):
        cols = ctx.shared_features
        if not all(ds.has_values(cols) for ds in (ctx.current, ctx.reference)):
            raise Unavailable("Needs a feature with values on both sides")
        now, before = (self._keys(ctx, side.df[cols]) for side in (ctx.current, ctx.reference))
        first = {}  # position in the reference of each row there
        for i, key in enumerate(before):
            first.setdefault(key, i)
        shared = np.flatnonzero([key in first for key in now])
        n, size = len(shared), len(now)
        metrics = {"overlap_share": n / size, "overlap_rows": n}
        near, looked_at = self._near(ctx, cols, marked(shared, size))
        close = int((near >= 0).sum())
        metrics.update({"near_overlap_share": close / looked_at, "near_overlap_rows": close})
        if close:
            table = ctx.current.df[cols]
            other = mixed_up(table, ctx.seed, go_together(table, 0.9999))
            other = self._near(ctx, cols, marked(shared, size), other)[0] >= 0
            metrics["chance.near_overlap_share"] = most_by_chance(other, size)
        if not n and not close:
            return Measured(metrics)
        if n:
            metrics["chance.overlap_share"] = self._chance(ctx, cols, before)
        names = ctx.reference.df.index

        def twin(at):
            return row_names(names, [first.get(now[i], near[i]) for i in np.atleast_1d(at)])

        # Rows to remove are only those that are equal. The others are for you to look at.
        hit = marked(shared, size) if n else near >= 0
        beside = {("Same as" if n else "Close to") + " reference row": twin}
        return Measured(metrics, Rows(hit, beside=beside))

    def _near(self, ctx, cols: list, shared: np.ndarray, table=None) -> tuple:
        """(for each row, the place of a nearly equal one in the reference or -1, how many rows
        were looked at). Those that are equal are not among them."""
        size, out = len(shared), np.full(len(shared), -1)
        rows = np.random.default_rng(ctx.seed).permutation(size)[: self.MOST]
        look = rows[~shared[rows]]
        if len(look):
            table = ctx.current.df if table is None else table
            now, before = table[cols].iloc[look], ctx.reference.df[cols]
            out[look] = near_copies(now, before, ctx.kinds)
        return out, len(rows)

    @staticmethod
    def _chance(ctx, cols: list, before: np.ndarray) -> float:
        """The largest share of rows to expect on both sides. By chance, a row is no more often in
        the reference than a row of the reference has a twin there."""
        size = len(ctx.current)
        now, old = (
            RowOverlap._keys(ctx, mixed_up(side.df[cols], ctx.seed + k))
            for k, side in enumerate((ctx.current, ctx.reference))
        )
        twins = pd.Series(before).duplicated(keep=False).to_numpy()
        return min(most_by_chance(np.isin(now, old), size), most_by_chance(twins, size, times=1))

    @staticmethod
    def _keys(ctx, table: pd.DataFrame) -> np.ndarray:
        # One file can hold a date or a number as text, and the other one not.
        now, before = ctx.current.df, ctx.reference.df
        numbers = [c for c in table if is_number(now[c]) != is_number(before[c])]
        return row_keys(table, dates=ctx.features_of(DATE), numbers=numbers).to_numpy()

    def show(self, found):
        metrics = found.metrics
        close = metrics["near_overlap_rows"]
        are = "is" if close == 1 else "are"
        if not metrics["overlap_rows"]:
            if not close:
                return Shown("No shared rows.")
            near = f"{plural(close, 'row')} {are} nearly the same as one of the reference."
            chance = metrics["near_overlap_share"] <= metrics["chance.near_overlap_share"]
            if chance:
                return Shown([near, "With this many rows, that can happen by chance."])
            near += " Look at them side by side first. They can be two cases that are much alike."
            return Shown(near, rows="Nearly equal rows")
        many = says(metrics["overlap_rows"], "row", "appear")
        chance = metrics["overlap_share"] <= metrics["chance.overlap_share"]
        return Shown(
            [
                f"{many} on both sides, comparing features only.",
                BY_CHANCE if chance else "",
                f"{plural(close, 'more row')} {are} nearly the same." if close else "",
            ],
            rows="Rows that are on both sides",
            fix="" if chance else "df = df[~{rows}]",
        )


class IndexOverlap(SplitCheck):
    name = "Shared IDs"
    aka = "index train test leakage"
    weight = 8
    question = "Do the same IDs appear on both sides?"
    advice = (
        "Keep every ID on one side of the split. If the same customer is on both, the model can "
        "recognise them."
    )
    requires = ("reference", "index")
    finds_rows = True
    labels = {
        "shared_id_share": ("Share of current IDs also in the reference", "pct"),
        "shared_ids": ("Shared IDs", "int"),
    }

    def default_conditions(self, found):
        return [
            Condition("shared_id_share", eq(0), WARN),
            Condition("shared_id_share", lte(0.01), FAIL),
        ]

    def measure(self, ctx):
        if ctx.reference.index is None:
            raise Unavailable("The reference needs an ID column too")
        now, old = (with_places(ds.df[ds.index]) for ds in (ctx.current, ctx.reference))
        if now.empty or old.empty:
            raise Unavailable(f"No row{'' if now.empty else ' of the reference'} has an ID")
        every, known = as_str(now.astype(object)), {*as_str(old.astype(object))}
        ids, size = pd.unique(every), len(ctx.current)
        shared = [k for k in ids if k in known]
        metrics = {"shared_id_share": len(shared) / len(ids), "shared_ids": len(shared)}
        both = marked(now.index[[k in known for k in every]], size)
        rows = Rows(both, first=[ctx.current.index]) if shared else None
        return Measured(metrics, rows, shared=shared, no_id=size - len(now))

    def show(self, found):
        many = len(found.shared)
        summary = f"{says(many, 'ID', 'appear')} on both sides." if many else "No shared IDs."
        return Shown(
            [summary, not_counted(found.no_id, "ID")],
            rows="Rows with a shared ID",
            fix="df = df[~{rows}]" if many else "",
        )


class DateOverlap(SplitCheck):
    name = "Time order"
    aka = "date train test leakage duplicates overlap"
    weight = 7
    question = "Does the current data start after the reference ends?"
    advice = (
        "Split by time instead of at random. Otherwise the model is judged on a past it has "
        "already seen."
    )
    requires = ("reference", "datetime")
    finds_rows = True
    labels = {
        "earlier_share": ("Share of current rows from before the reference ends", "pct"),
        "shared_share": ("Share of current rows with a timestamp also in the reference", "pct"),
    }

    def default_conditions(self, found):
        return [Condition("earlier_share", eq(0), WARN)]

    def measure(self, ctx):
        if ctx.reference.datetime is None:
            raise Unavailable("The reference needs a datetime column too")
        when = on_one_clock({side: ds.df[ds.datetime] for side, ds in ctx.sides.items()})
        old, now = (when[side].dropna() for side in ("reference", "current"))
        if old.empty or now.empty:
            raise Unavailable(f"No row{'' if now.empty else ' of the reference'} has a date")
        return Measured(
            {
                "earlier_share": float((now <= old.max()).mean()),
                "shared_share": float(now.isin(set(old)).mean()),
            },
            Rows(when["current"] <= old.max(), first=[ctx.current.datetime]),
            chart=timeline(when),
            ranges={"reference": (old.min(), old.max()), "current": (now.min(), now.max())},
            no_date=len(ctx.current) - len(now),
        )

    def show(self, found):
        share = found.metrics["earlier_share"]
        ends = [
            [found.names.of(side), *(end.strftime("%Y-%m-%d %H:%M") for end in ends)]
            for side, ends in found.ranges.items()
        ]
        said = fmt_value(share, "pct")
        summary = f"{said} of current rows are not later than the last reference row."
        return Shown(
            [summary, not_counted(found.no_date, "date")],
            [
                *filter(None, [found.chart]),
                B.table("Time ranges", [("Dataset", "str"), ("From", "str"), ("To", "str")], ends),
            ],
            rows="Rows from before the reference ends",
            fix="df = df[~{rows}]" if share < 0.5 else "",
        )


CHECKS = [SampleSize, RowOverlap, IndexOverlap, DateOverlap]

__all__ = [c.__name__ for c in CHECKS]
