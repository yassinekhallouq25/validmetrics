"""Where does the model do worse? Groups of rows that are searched for."""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from ...calc.encode import Unit, encode
from ...calc.kinds import CAT, KIND_WORDS, NUM
from ...calc.segments import find_segments
from ...calc.values import near_one
from ...core import WARN, Condition, Measured, Shown, gte
from ...display import blocks as B
from ...display.examples import Rows, marked
from ...errors import Unavailable
from ...wording import fmt_value, not_counted
from .base import ModelCheck
from .per_row import Yardstick, each_row, levels, named_column, usual_error, yardstick
from .scoring import rows_used, true_and_predicted

# ---- quality across two features ----


class _Cells(NamedTuple):
    """The average quality for each combination of two features."""

    down: str
    across: str
    mean: pd.DataFrame
    rows: pd.DataFrame  # how many each average rests on
    inside: list  # places [row, column] of the cells that lie in a segment

    @classmethod
    def of(cls, values, frame: pd.DataFrame, names, **how) -> _Cells:
        """names: the feature that goes down, and the one that goes across

        how: kinds, bins, min_rows, and optionally cuts (see ``levels``) and inside (True for the
        rows of a segment to outline)
        """
        kinds, cuts = how["kinds"], how.get("cuts", {})
        both = [levels(frame[c], kinds.get(c, CAT), how["bins"], cuts.get(c, ())) for c in names]
        cells = pd.Series(values).groupby(both, observed=False)
        mean, size = cells.mean().unstack(), cells.size().unstack()
        mean = mean.where(size >= how["min_rows"])
        mean = mean.loc[(size.sum(axis=1) > 0), (size.sum(axis=0) > 0)]
        size, places = size.loc[mean.index, mean.columns], []
        if not np.isfinite(mean.to_numpy(dtype=float)).any():
            raise Unavailable("Too few rows per cell")
        if how.get("inside") is not None:
            part = pd.Series(np.asarray(how["inside"], dtype=float))
            part = part.groupby(both, observed=False).mean().unstack()
            places = np.argwhere(part.loc[mean.index, mean.columns].to_numpy() > 0.99)
        return cls(*map(str, names), mean, size, places)

    def drawn(self, title: str, stick: Yardstick, marks: list, note: str = "") -> dict:
        v = self.mean.to_numpy(dtype=float)
        return B.matrix(
            title,
            [str(k) for k in self.mean.index],
            [str(k) for k in self.mean.columns],
            v,
            "seq",
            stick.fmt,
            self.down,
            self.across,
            labels=self.rows.to_numpy(),
            top=1.0 if stick.is_share else float(np.nanmax(v)) or 1.0,
            marks=marks,
            note=note,
        )


class _Weak(NamedTuple):
    """A group of rows where the model does worse."""

    rule: str
    features: list
    score: float
    low: float  # the range that the true score probably lies in
    high: float
    share: float  # of all rows
    rows: int  # that the score rests on
    ratio: float  # to the average. Below 1 is worse, for errors too
    is_weak: bool  # or only a little below the average


class WeakSegments(ModelCheck):
    """``cost`` looks for where mistakes cost the most, instead of where most are made."""

    name = "Weak segments"
    aka = "weak segments performance, slices"
    weight = 6
    question = "Where does the model fail more than its average suggests?"
    advice = (
        "Look at these rows first. More examples, a better feature or a separate rule for the "
        "segment often helps."
    )
    requires = ("label", "predictions")
    finds_rows = True
    labels = {
        "worst_ratio": ("Weakest segment relative to the average", "pct"),
        "weak_segments": ("Weak segments", "int"),
    }

    def __init__(
        self,
        min_share: float = 0.05,
        max_features: int = 6,
        sample: int = 20000,
        cost: Optional[Callable] = None,
    ):
        super().__init__()
        self.min_share, self.max_features, self.sample = min_share, max_features, sample
        self.cost = cost

    def default_conditions(self, found):
        limits = [Condition("worst_ratio", gte(found.limit), WARN)]
        return limits + self._on_most_rows(found, limits)

    def measure(self, ctx):
        stick, frames = yardstick(ctx, self.cost), ctx.frames
        # How far below the average a segment may fall. Errors vary more than shares.
        limit = 0.8 if stick.is_share else 0.6
        values = each_row(ctx, self.cost)
        error = 1 - values if stick.is_share else values
        usual = usual_error(ctx, self.cost, error)
        cols = [c for c in frames.columns() if frames.of()[c].notna().any()]
        order = np.random.default_rng(ctx.seed).permutation(len(error))[: self.sample]
        if len(order) < 200 or not cols:
            raise Unavailable("Needs at least 200 labelled rows and one feature")
        frame = frames.of()[cols][ctx.predictions.kept()].iloc[order]
        found, overall = find_segments(
            frame, frames.kinds, (error / usual)[order], ctx.seed, self.min_share, self.max_features
        )
        found = [q for q in found if q.sure]
        seen = error[order]
        segments = [self._described(q, overall, seen, stick, limit, frames) for q in found]
        weak = [q for q, s in zip(found, segments) if s.is_weak]
        metrics = {
            "worst_ratio": segments[0].ratio if segments else 1.0,
            "weak_segments": len(weak),
            "overall": float(1 - seen.mean() if stick.is_share else seen.mean()),
            **rows_used(ctx, len(order)),
        }
        searched = self.max_features if len(cols) > self.max_features else None
        if not segments:
            return Measured(metrics, segments=[], limit=limit, searched=searched)
        frame = frame.reset_index(drop=True)
        return Measured(
            metrics,
            self._mistakes(ctx, weak or found[:1], error, order),
            segments=segments,
            searched=searched,
            around=self._around((weak or found)[:4], frame, values[order], frames.kinds),
            stick=stick,
            limit=limit,
            by_size=bool(np.ptp(usual) > 0),
            looked_at=len(order) if len(order) < len(error) else None,
        )

    @staticmethod
    def _described(q, overall: float, error, stick: Yardstick, limit: float, frames) -> _Weak:
        def score(e):
            """The score people know: the share of right answers, or the error itself."""
            return 1 - e if stick.is_share else e

        here = error[q.measured]
        (near,), power = near_one(here)
        value, off = (np.ldexp(v, power) for v in (near.mean(), near.std(ddof=1)))
        value, off = float(value), float(off / np.sqrt(len(here)))
        ends = score(value - 1.96 * off), score(value + 1.96 * off)
        high = min(1.0, max(ends)) if stick.is_share else max(ends)
        if stick.is_share:
            ratio = (1 - q.value) / (1 - overall) if overall < 1 else 1.0
        else:
            ratio = overall / q.value if q.value else 1.0
        return _Weak(
            q.rule,
            list(dict.fromkeys(map(frames.base, q.columns))),
            score(value),
            max(0.0, min(ends)),
            high,
            q.share,
            q.rows,
            ratio,
            ratio < limit,
        )

    @staticmethod
    def _around(segments: list, frame: pd.DataFrame, values, kinds: dict) -> list:
        """(name, rule, quality all around the segment across the features that define it)"""
        out = []
        for k, q in enumerate(segments, 1):
            name = " and ".join(map(str, q.columns))
            if len(q.columns) == 2:
                how = dict(kinds=kinds, bins=5, min_rows=10, cuts=q.cuts, inside=q.inside)
                try:
                    around = _Cells.of(values, frame, q.columns[::-1], **how)
                except Unavailable:  # too few rows per cell
                    continue
            else:
                (c,) = q.columns
                level = levels(frame[c], kinds[c], 8, q.cuts.get(c, ()))
                around = pd.DataFrame({"mean": values, "inside": q.inside.astype(float)})
                around = around.groupby(level, observed=False).mean().dropna()
            out.append((f"{k}. {name}", q.rule, around))
        return out

    @staticmethod
    def _mistakes(ctx, segments: list, error: np.ndarray, order: np.ndarray) -> Rows:
        """Where the model went wrong inside these segments, the worst rows first."""
        inside = np.zeros(len(error), dtype=bool)
        for q in segments:
            inside[order[q.inside]] = True
        places = np.flatnonzero(ctx.predictions.kept())
        return Rows(
            marked(places[inside & (error > 0)], len(ctx.current)),
            first=list(dict.fromkeys(ctx.frames.base(c) for q in segments for c in q.columns)),
            hidden=[ctx.label],
            beside=true_and_predicted(ctx),
            order=places[np.argsort(-error, kind="stable")],
        )

    def show(self, found):
        segments, where = found.segments, ""
        lost = not_counted(found.metrics["missing_predictions"], "prediction")
        by_size = "Larger errors on larger amounts are not counted as weak."
        by_size = (
            by_size if found.metrics.get("weak_segments") and found.data.get("by_size") else ""
        )
        if found.searched:
            where = f"Searched in the {found.searched} features that errors depend on most."
        if not segments:
            return Shown(["No segment is reliably worse than the average.", where, lost])
        word, fmt, as_share = found.stick
        rows = "rows looked at" if found.looked_at else "rows"
        overall, top = found.metrics["overall"], segments[0]
        # Next to amounts of its own size, one can be off by more than others, but still by little.
        worse = top.score < overall if as_share else top.score > overall
        said = (
            f"{word} is {fmt_value(top.score, fmt)} where {top.rule}, "
            f"against {fmt_value(overall, fmt)} in all {rows}."
        )
        items = [B.item(s.rule, s.score, flag=s.is_weak, low=s.low, high=s.high) for s in segments]
        chart = B.bars(
            f"{word} by segment",
            items,
            fmt,
            line=overall,
            line_label=f"all {rows}",
            note="Each segment is found on one half of the rows and measured on the other. Only "
            "those that chance does not explain are shown. Thin lines show the range that the true "
            "value probably lies in.",
        )
        notes, only = {}, "only " if as_share else ""
        for s in (s for s in segments if s.is_weak):
            text = f"{word} is {only}{fmt_value(s.score, fmt)} where {s.rule}"
            for c in s.features:
                notes.setdefault(str(c), []).append((text, True))
        head = [("Segment", "str"), (word, fmt), ("Share of rows", "pct"), ("Rows measured", "int")]
        sizes = [[s.rule, s.score, s.share, s.rows] for s in segments]
        return Shown(
            [
                "" if top.is_weak else "No segment is much worse than the average.",
                said if top.is_weak or worse else "",
                by_size,
                where,
                lost,
            ],
            [chart, *self._maps(found), B.table("Segment sizes", head, sizes)],
            notes,
            rows=f"{'Mistakes' if as_share else 'Largest errors'} in the weak segments",
            rows_note=f"Looked for in {found.looked_at:,} random rows." if found.looked_at else "",
        )

    @staticmethod
    def _maps(found) -> list:
        views, stick = [], found.stick
        for name, rule, around in found.around:
            title = f"{stick.name} by {name.split('. ', 1)[1]}"
            if isinstance(around, _Cells):
                note = f"The outline is where {rule}."
                block = around.drawn(title, stick, around.inside, note)
            else:
                items = [
                    B.item(str(k), mean, flag=inside > 0.99)
                    for k, mean, inside in around.itertuples()
                ]
                block = B.bars(title, items, stick.fmt, note=f"The segment is where {rule}.")
            views.append({"name": name, "blocks": [block]})
        return [B.tabs("Around the weak segments", views)] if views else []


class SegmentHeatmap(ModelCheck):
    """Score of the model across two features.

    Without names, the two that matter most for errors are used. ``cost`` replaces the score.
    """

    name = "Performance map"
    aka = "segment performance, slices"
    question = "How does quality vary across two features at once?"
    requires = ("label", "predictions")
    labels = {"lowest_cell": ("Weakest cell", "num")}

    def __init__(
        self, x=None, y=None, bins: int = 6, min_rows: int = 25, cost: Optional[Callable] = None
    ):
        super().__init__()
        self.x, self.y, self.bins, self.min_rows, self.cost = x, y, bins, min_rows, cost

    def default_conditions(self, found):
        return self._on_most_rows(found)

    def measure(self, ctx):
        stick, values = yardstick(ctx, self.cost), each_row(ctx, self.cost)
        frame = ctx.frames.of()[ctx.predictions.kept()].reset_index(drop=True)
        cols = ctx.frames.columns()
        if len(cols) < 2 or len(values) < 200:
            raise Unavailable("Needs two features and at least 200 labelled rows")
        good = values if stick.is_share else -values  # higher is better, for errors too
        x, y = self._features(ctx, frame[cols], good)
        kinds = dict(ctx.frames.kinds)
        for c in (c for c in (x, y) if c not in frame):  # you named one that is no such feature
            values_of_all, kinds[c] = named_column(ctx, c)
            frame[c] = values_of_all[ctx.predictions.kept()].reset_index(drop=True)
            if kinds[c] not in (NUM, CAT):
                what = KIND_WORDS[kinds[c]]
                raise Unavailable(f"Needs numbers or categories, and {c} is a {what}")
        how = dict(kinds=kinds, bins=self.bins, min_rows=self.min_rows)
        cells = _Cells.of(values, frame, (y, x), **how)
        v = cells.mean.to_numpy(dtype=float)
        weakest = np.nanmin(v) if stick.is_share else np.nanmax(v)
        place = np.argwhere(v == weakest)[0]
        shown = int(cells.rows.to_numpy()[np.isfinite(v)].sum())
        metrics = {"lowest_cell": float(weakest), **rows_used(ctx, shown)}
        return Measured(metrics, cells=cells, weakest=place, stick=stick)

    def _features(self, ctx, frame: pd.DataFrame, good: np.ndarray) -> list:
        """The features you named, completed with those that matter most for errors."""
        chosen = [c for c in (self.x, self.y) if c is not None]
        if len(chosen) == 2:
            return chosen
        leaf = max(20, len(good) // 50)
        tree = DecisionTreeRegressor(max_depth=5, min_samples_leaf=leaf, random_state=ctx.seed)
        tree.fit(encode(frame, ctx.frames.kinds).to_numpy(), Unit.of(good).put(good))
        ranked = frame.columns[np.argsort(-tree.feature_importances_, kind="stable")]
        return [*chosen, *(c for c in ranked if c not in chosen)][:2]

    def show(self, found):
        cells, stick, (i, j) = found.cells, found.stick, found.weakest
        y, x, mean = cells.down, cells.across, cells.mean
        lowest = fmt_value(found.metrics["lowest_cell"], stick.fmt)
        return Shown(
            [
                f"{stick.name} is weakest at {lowest}, where {y} is {mean.index[i]} and {x} is "
                f"{mean.columns[j]}.",
                not_counted(found.metrics["missing_predictions"], "prediction"),
            ],
            [cells.drawn(f"{stick.name} by {y} and {x}", stick, [(i, j)])],
        )
