"""What do the predicted probabilities tell, and which threshold fits?"""

from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

from ...calc.counts import histogram
from ...calc.kinds import NUM
from ...calc.scores import Chances, brier, others
from ...calc.segments import find_segments
from ...core import WARN, Condition, Measured, Shown, gte, lt
from ...data.mixups import most_likely, reaches, tells_no_class
from ...data.predictions import NEARLY_ALL
from ...display import blocks as B
from ...errors import NotApplicable, Unavailable
from ...wording import fmt_value, not_counted, plural, small, unnoticed
from .base import DECIDED, ModelCheck
from .scoring import about_rebuilt, if_there, never_learned, rows_rated

NEEDS = ("label", "predictions", "classification")


def _two_classes(ctx) -> Chances:
    """The rows with a label and probabilities, for checks on the probability of one class."""
    chances = ctx.predictions.chances()
    if len(ctx.classes) != 2:
        raise NotApplicable("Only applies to two-class problems")
    return chances


def _negative(ctx, y: np.ndarray) -> str:
    """What to call the rows that are not of the positive class."""
    no, yes = ctx.classes
    return f"not {yes}" if others(ctx.classes, y) else no


def _unrated(found) -> str:
    """A sentence about the rows with a label that have no probability."""
    return not_counted(found.metrics["missing_probas"], "probability")


def separation_of(p: np.ndarray, yes: np.ndarray) -> Optional[dict]:
    """How the probability of a class is spread: for the rows that have it, and for all others."""
    if not 0 < yes.sum() < len(yes):
        return None
    return histogram(pd.Series(p[yes]), pd.Series(p[~yes]), NUM)


def by_true_class(shares: dict, name: str, rest: str) -> dict:
    return B.dist(
        f"Predicted probability of {name}, by true class",
        {**shares, "names": [name, rest]},
        "The less the two overlap, the better the model separates them.",
    )


# ---- the checks ----


class _At(NamedTuple):
    """What happens at one threshold."""

    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def f1(self) -> float:
        return 2 * self.tp / max(1, 2 * self.tp + self.fp + self.fn)


def _shortest(low: float, high: float) -> float:
    """The number with the fewest digits above ``low`` and up to ``high``. As a threshold, any of
    them picks the same rows."""
    for digits in range(17):
        step = 10.0**-digits
        for v in (round(high, digits), round(high - step, digits)):
            if low < v <= high and not reaches(np.array(low), v):
                return v
    return high


class ThresholdExplorer(ModelCheck):
    name = "Decision threshold"
    aka = "cutoff, class separation"
    question = "What do you gain and lose by moving the decision threshold?"
    rests_on = "proba_coverage"
    requires = NEEDS
    labels = {
        "best_f1_threshold": ("Threshold with the best F1", "num"),
        "best_f1": ("Best F1", "score"),
    }

    def default_conditions(self, found):
        return self._on_most_rows(found)

    def measure(self, ctx):
        truth, proba = _two_classes(ctx)
        y, p = truth.astype(str) == ctx.classes[1], proba[:, 1]
        if not 0 < y.sum() < len(y):  # any threshold catches all of them, or none
            raise Unavailable("Needs rows of both classes")

        def at(t: float) -> _At:
            hit = reaches(p, t)
            tp, fp = int((hit & y).sum()), int((hit & ~y).sum())
            return _At(t, tp, fp, int(y.sum()) - tp, int((~y).sum()) - fp)

        # Score each distinct cutoff once, keeping equal probabilities together.
        levels, codes, counts = np.unique(p, return_inverse=True, return_counts=True)
        hits = np.bincount(codes, weights=y)
        tp = hits[::-1].cumsum()[::-1]
        f1 = 2 * tp / (y.sum() + counts[::-1].cumsum()[::-1])
        top = int(f1.argmax())
        best = at(_shortest(float(levels[top - 1]) if top else -1.0, float(levels[top])))
        grid = set(np.round(np.linspace(0, 1, 101), 2))
        grid.add(best.threshold)
        if ctx.threshold is not None:
            grid.add(ctx.threshold)
        curve = [at(float(t)) for t in sorted(grid)]
        return Measured(
            {"best_f1_threshold": best.threshold, "best_f1": best.f1, **rows_rated(ctx)},
            classes=(_negative(ctx, truth), ctx.classes[1]),
            curve=curve,
            yours=None if ctx.threshold is None else at(ctx.threshold),
            separation=separation_of(p, y),
        )

    def show(self, found):
        (neg, pos), yours = found.classes, found.yours
        start = 0.5 if yours is None else yours.threshold
        curve = [list(point) for point in found.curve]
        blocks = [
            B.threshold("Precision and recall by threshold", pos, neg, curve, start),
            by_true_class(found.separation, pos, neg),
        ]
        summary = f"F1 for {pos} peaks at a threshold of {found.metrics['best_f1_threshold']}"
        if yours is not None:
            peak, here = (fmt_value(v, "score") for v in (found.metrics["best_f1"], yours.f1))
            compared = "the same" if here == peak else here
            summary += f", at {peak}. At yours, {yours.threshold}, it is {compared}"
        more = "Choose the final value on validation data."
        odd = about_rebuilt(found.metrics, found.classes, "The curve and the scores")
        return Shown([f"{summary}.", _unrated(found), odd, more], blocks)


class _Top(NamedTuple):
    """What acting on the rows with the highest scores gives."""

    share: float  # of all rows
    rows: int
    positive: float  # share of these rows
    caught: float  # share of all positives
    lift: float


class GainsCurve(ModelCheck):
    name = "Gains by score"
    aka = "lift curve, cumulative gains"
    question = "If you act only on the highest scores, how much do you catch?"
    rests_on = "proba_coverage"
    requires = NEEDS
    labels = {
        "lift_at_10": ("Lift in the top 10%", "num"),
        "captured_at_10": ("Share of positives in the top 10%", "pct"),
        "separation": ("Largest separation of the classes (KS)", "pct"),
    }

    def default_conditions(self, found):
        return self._on_most_rows(found)

    def measure(self, ctx):
        s, r, pos = _two_classes(ctx), if_there(ctx.predictions.chances), ctx.classes[1]
        now = self._gains(s, pos)
        if now is None:
            raise Unavailable("Needs rows of both classes")
        before = None if r is None else self._gains(r, pos)
        base, n = float((s.y.astype(str) == pos).mean()), len(s.y)

        def caught(share, curve=now):
            return np.interp(share, curve[0], curve[1])

        grid, top = np.linspace(0, 1, 101), []
        for q in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
            if q * n >= 5:
                c = float(caught(q))
                top.append(_Top(q, int(round(q * n)), c * base / q, c, c / q))
        tenth = float(caught(0.1))
        both = {"current": now, "reference": before}
        return Measured(
            {
                "lift_at_10": tenth / 0.1,
                "captured_at_10": tenth,
                "separation": now[2],
                **rows_rated(ctx),
            },
            positive=pos,
            base=base,
            tenths=self._tenths(s, pos),
            tenths_before=None if before is None else self._tenths(r, pos),
            top=top,
            curves={
                side: np.column_stack([grid, caught(grid, curve)])
                for side, curve in both.items()
                if curve is not None
            },
        )

    @staticmethod
    def _tenths(s, pos) -> list:
        """The share of positives in each tenth of the rows, the highest scores first. Rows with
        the same score share theirs, because nothing tells which one comes first."""
        yes, p = (s.y.astype(str) == pos).astype(float), s.proba[:, 1]
        if len(yes) < 100:
            return []
        level, code = np.unique(-p, return_inverse=True)
        mean = np.bincount(code, yes) / np.bincount(code)
        order = np.argsort(-p, kind="stable")
        return [float(mean[code[g]].mean()) for g in np.array_split(order, 10)]

    @staticmethod
    def _gains(s, pos):
        """(share of rows, share of positives, largest gap between the classes).

        Starts with the highest scores. Rows with equal scores move together, so their order
        cannot matter.
        """
        y, p = s.y.astype(str) == pos, s.proba[:, 1]
        if not 0 < y.sum() < len(y):
            return None
        level, code = np.unique(-p, return_inverse=True)
        size = np.bincount(code, minlength=len(level))
        hits = np.bincount(code, y, minlength=len(level))
        x = np.append(0, np.cumsum(size) / len(y))
        tp = np.append(0, np.cumsum(hits) / y.sum())
        fp = np.append(0, np.cumsum(size - hits) / (~y).sum())
        return x, tp, float(np.abs(tp - fp).max())

    def show(self, found):
        pos, metrics = found.positive, found.metrics
        cols = [
            ("Rows acted on", "str"),
            ("Rows", "int"),
            (f"Share that is {pos}", "pct"),
            (f"Share of all {pos}", "pct"),
            ("Lift", "num"),
        ]
        rows = [[f"Top {t.share:.0%}", *t[1:]] for t in found.top]
        series = [{"role": side, "points": points} for side, points in found.curves.items()]
        x_title = "Share of rows, highest scores first"
        title = f"Gains curve: share of {pos} caught"
        summary = f"The top 10% of scores holds {fmt_value(metrics['captured_at_10'], 'pct')} of "
        summary += f"all {pos}, {fmt_value(metrics['lift_at_10'])} times as many as a random pick."
        return Shown(
            [summary, _unrated(found), about_rebuilt(metrics, ("", pos), "The scores")],
            [
                B.line(title, series, x_title, "", "pct", "pct", diagonal=True),
                *self._by_tenth(found),
                B.table("What acting on the top scores gives", cols, rows),
            ],
        )

    @staticmethod
    def _by_tenth(found) -> list:
        if not found.tenths:
            return []
        before = found.tenths_before or [None] * 10
        names = ["Top 10%", *(f"{k}0 to {k + 1}0%" for k in range(1, 10))]
        items = [B.item(*one, ref=ref) for *one, ref in zip(names, found.tenths, before)]
        chart = B.bars(
            f"Share that is {found.positive}, from the highest scores to the lowest",
            items,
            "pct",
            line=found.base,
            line_label="all rows",
            legend=any(before),
            note="In a good order, each bar is shorter than the one above it.",
        )
        return [chart]


class _Gap(NamedTuple):
    """How far probabilities are from how often they came true."""

    of: Optional[str]  # the class, or None when they are of the one that is most likely
    size: float  # on average
    chance: float  # that of perfect probabilities, on average
    most: float  # and at most
    points: list  # (predicted, observed), for the chart

    @property
    def beyond(self) -> float:
        """How much of it chance does not explain."""
        return self.size - self.chance if self.size > self.most else 0.0


class _Group(NamedTuple):
    """Rows whose probabilities are off in the same direction."""

    rule: str
    came: float  # share that is of the positive class
    told: float  # the average probability of it
    rows: int
    chance: float  # how much of the gap can be luck

    @property
    def gap(self) -> float:
        return abs(self.came - self.told)


def _sure_gap(group: _Group) -> float:
    return group.gap - group.chance


class Calibration(ModelCheck):
    name = "Calibration"
    aka = "calibration score, reliability diagram, Brier score"
    question = "When the model says 80%, is it right 80% of the time?"
    advice = (
        "Calibrate the probabilities on held-out data, for example with scikit-learn's "
        "CalibratedClassifierCV. Where only some groups are off, the model misses what is special "
        "about them, so look for a feature that tells."
    )
    rests_on = "proba_coverage"
    requires = NEEDS
    labels = {
        "calibration_error": ("Average gap", "pct"),
        "chance_gap": ("Gap that chance alone would give", "pct"),
        "excess_gap": ("Gap beyond chance", "pct"),
        "brier": ("Brier score", "num"),
        "group_gap": ("Largest gap of a group, as measured", "pct"),
        "excess_group_gap": ("Largest gap of a group, beyond chance", "pct"),
    }
    MUCH = 0.05  # from here on a gap beyond chance counts

    def default_conditions(self, found):
        limits = [Condition("excess_gap", lt(self.MUCH), WARN)]
        if "excess_group_gap" in found.metrics:
            limits.append(Condition("excess_group_gap", lt(found.much), WARN))
        if 0 < found.metrics.get("decided_share", 0) < NEARLY_ALL:  # a gap of a few says little
            limits.append(Condition("decided_share", gte(NEARLY_ALL), WARN))
        return limits + self._on_most_rows(found, limits)

    def measure(self, ctx):
        (y, proba), classes = ctx.predictions.chances(), ctx.classes
        y = y.astype(str)
        new = {c: int((y == c).sum()) for c in others(classes, y)}
        rows, decided = len(y), {}
        if len(classes) == 2:
            # One of them is what the other leaves over, unless a row can be of neither class.
            either = [(proba, classes), (proba[:, ::-1], classes[::-1])][: 2 if new else 1]
            gaps = [self._gap(names[1], p[:, 1], y == names[1], ctx.seed) for p, names in either]
            worst = max(range(len(gaps)), key=lambda k: gaps[k].beyond)
            # Only the gap follows the worst class. Limits on Brier track the positive one.
            gap, score = gaps[worst], brier(y, proba, classes)
        else:
            gap, rows = self._gap_of_the_top(y, proba, classes, ctx.seed)
            decided = dict(zip(DECIDED, (rows / len(y), len(y) - rows)))
            score = brier(y, proba, classes)
        groups, more, much = {}, {}, 0.1
        if len(classes) == 2 and not new:
            yes = (y == classes[1]).astype(float)
            groups = self._groups(ctx, yes, proba[:, 1])
            if groups is not None:
                every = [g for side in groups.values() for g in side]
                most = max((g.gap for g in every), default=0.0)
                sure = max((g.gap - g.chance for g in every), default=0.0)
                # Of a class with 4% of the rows, 5 points are more than twice as many.
                rate = float(min(yes.mean(), 1 - yes.mean()))
                much = round(min(0.1, max(0.03, rate)), 2)
                more = {"group_gap": most, "excess_group_gap": max(0.0, sure)}
        names = ("calibration_error", "chance_gap", "excess_gap")
        gaps = (None,) * 3 if gap is None else (gap.size, gap.chance, gap.beyond)
        return Measured(
            {**dict(zip(names, gaps)), "brier": score, **more, **rows_rated(ctx), **decided},
            no_value=dict.fromkeys(names, "no row has a most likely class"),
            weak="" if gap is None else self._weak(gap, rows),
            gap=gap,
            new=new,
            groups=groups or {},
            much=much,
            positive=classes[-1],
            classes=classes,
            spread=histogram(pd.Series(proba[:, 1]), None, NUM) if len(classes) == 2 else None,
        )

    def _gap_of_the_top(self, y: np.ndarray, proba: np.ndarray, classes: list, seed: int) -> tuple:
        """(the gap of the most likely class, how many rows have one). The order of the classes
        makes no difference: where some share the first place, each of them counts for its part, and
        a row with the same probability for all of them says nothing about it."""
        some = ~tells_no_class(proba)
        if not some.any():
            return None, 0
        y, proba = y[some], proba[some]
        top = most_likely(proba)
        right = (top & (y[:, None] == np.array(classes))).any(axis=1)
        return self._gap(None, proba.max(axis=1), right, seed, top.sum(axis=1)), len(y)

    @staticmethod
    def _groups(ctx, yes: np.ndarray, said: np.ndarray) -> Optional[dict]:
        """{"Too low": groups of rows that are positive more often than the model says, and "Too
        high": those that are less often}. None when there is nothing to search in."""
        names = ctx.frames.columns()
        if len(yes) < 200 or not names:
            return None
        keep = ctx.has_label() & ctx.predictions.with_proba()
        pick = np.random.default_rng(ctx.seed).permutation(len(yes))[:20000]
        frame = ctx.frames.of()[keep][names].iloc[pick]
        yes, said = yes[pick], said[pick]
        out = {}
        for side, sign in (("Too low", 1), ("Too high", -1)):
            found, _ = find_segments(frame, ctx.frames.kinds, sign * (yes - said), ctx.seed)
            groups = []
            for q in found:
                if q.sure and q.value > 1.64 * q.error:
                    came, told = (float(v[q.measured].mean()) for v in (yes, said))
                    # What chance alone does to a model that is right, also where all are positive.
                    rows, sure = max(1, q.rows), said[q.measured]
                    error = max(q.error, float((sure * (1 - sure)).sum()) ** 0.5 / rows)
                    groups.append(_Group(q.rule, came, told, q.rows, 1.64 * error))
            out[side] = groups
        return out

    @staticmethod
    def _gap(of, said, right, seed: int, tied=1, rounds: int = 50) -> _Gap:
        """Average distance between probabilities and what happened, next to that of perfect
        probabilities in a sample of this size, by simulation.

        said:  the probability of each row
        right: whether that came true, and with ``tied`` classes, whether one of them did
        """
        bins = np.clip((said * 10 + 1e-9).astype(int), 0, 9)  # 0.4 is one, also when just below
        rows = np.bincount(bins, minlength=10)
        some = np.maximum(1, rows)
        mean = np.bincount(bins, said, minlength=10) / some

        def observed(came_true) -> np.ndarray:
            return np.bincount(bins, came_true / tied, minlength=10) / some

        def distance(share: np.ndarray) -> float:
            return float((rows * np.abs(mean - share)).sum() / len(said))

        rng, seen = np.random.default_rng(seed), observed(right)
        perfect = [distance(observed(rng.random(len(said)) < said * tied)) for _ in range(rounds)]
        chance = float(np.mean(perfect))
        most = chance + 2.33 * float(np.std(perfect))
        # Fewer rows only add noise to the picture.
        points = [[float(mean[k]), float(seen[k])] for k in np.flatnonzero(rows >= 10)]
        return _Gap(of, distance(seen), chance, most, points)

    def _weak(self, gap: _Gap, rows: int) -> str:
        """Why a pass says little: when chance alone gives a gap as large as the limit."""
        if gap.chance < self.MUCH:
            return ""
        seen = fmt_value(max(gap.most, gap.chance + self.MUCH), "pct")
        return unnoticed(plural(rows, "row"), f"a gap above {seen}", "A smaller one")

    def show(self, found):
        gap, blocks, what = found.gap, [], "Confidence in the top class"
        if gap is not None and gap.of is not None:
            what = f"Predicted probability of {gap.of}"
        if gap is not None and len(gap.points) > 1:
            series = [{"role": "current", "points": gap.points}]
            axes = what, "Observed frequency", "pct", "pct"
            blocks.append(B.line("Calibration curve", series, *axes, diagonal=True))
        if found.spread is not None:
            note = "Where bars are low, the curve rests on few rows."
            blocks.append(B.dist("How often each probability comes up", found.spread, note))
        said = "There is no most likely class whose probability could be compared."
        if gap is not None:
            size, chance = (fmt_value(v, "pct") for v in (gap.size, gap.chance))
            said = f"The {small(what)} is off by {size} on average. Chance alone would give "
            said += f"{chance}."
        equal, unsure = found.metrics.get("undecided_rows"), ""
        if equal:
            unsure = f"In {plural(equal, 'row')}, every class has the same probability. "
            unsure += "Only the Brier score counts them."
        views, note = [], "Measured on rows that played no part in finding the group."
        for side, groups in found.groups.items():
            if groups:
                items = [B.item(g.rule, g.came, ref=g.told) for g in groups]
                title = f"Share that is {found.positive}, and what the model says"
                names = ["Came true", "Predicted"]
                chart = B.bars(title, items, "pct", legend=True, note=note, names=names)
                views.append({"name": side, "blocks": [chart]})
        if views:
            blocks.append(B.tabs("Groups where the probabilities are off", views))
        most = max((g for side in found.groups.values() for g in side), default=None, key=_sure_gap)
        where = ""
        if most is not None and found.metrics["excess_group_gap"] >= found.much:
            told, came = (fmt_value(v, "pct") for v in (most.told, most.came))
            where = f"Where {most.rule}, the model says {told} on average, and {came} are "
            where += f"{found.positive}."
        odd = about_rebuilt(found.metrics, found.classes, "The gaps and the Brier score")
        return Shown([said, unsure, where, never_learned(found.new), _unrated(found), odd], blocks)
