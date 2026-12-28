"""Quality of predictions that are lists: several labels per row."""

from __future__ import annotations

from collections import Counter
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_list_like

from ...calc.values import name_of
from ...core import FAIL, WARN, Condition, Measured, Shown, gte, no_worse_than_reference
from ...data.mixups import about_one_class_twice, about_two_ways_to_write
from ...display import blocks as B
from ...display.examples import Rows, marked, spread_out
from ...errors import Unavailable, lacking
from ...wording import fmt_value, plural, says, small
from .base import ModelCheck, rows_behind
from .scoring import of_few_rows, with_reference


def _prf(right: float, said: float, true: float) -> tuple:
    """Precision, recall and F1 from counts."""
    p, r = right / said if said else 0.0, right / true if true else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def _scores(right: Counter, said: Counter, true: Counter) -> tuple:
    """(overall scores, scores of each name).

    The counts say how often each name was predicted correctly, predicted, and labelled.
    """
    precision, recall, f1 = _prf(sum(right.values()), sum(said.values()), sum(true.values()))
    each = {k: _prf(right[k], said[k], true[k]) for k in sorted(set(true) | set(said))}
    overall = {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "macro_f1": float(np.mean([scores[2] for scores in each.values()])),
    }
    # Without a row that has a name, nobody can tell whether it would be found.
    each = {k: v if true[k] else (v[0], None, None) for k, v in each.items()}
    names = ("precision", "recall", "f1")
    return overall, {f"{n}.{k}": v[i] for i, n in enumerate(names) for k, v in each.items()}


def _labels(v: Any, column, sep: Optional[str]) -> list:
    """The labels of one row, as they are. A gap is still in there."""
    if isinstance(v, str):
        return [w.strip() for w in v.split(sep) if w.strip()]
    if not is_list_like(v):
        raise ValueError(f"{column!r} should hold lists, or texts that sep= splits, not {v!r}")
    for w in v:
        if isinstance(w, (list, dict, set, np.ndarray)):
            raise ValueError(f"{column!r} has {w!r} inside a list, and a label is one value")
    return list(v)


def _is_gap(w: Any) -> bool:
    """None, nan, or what is left of an empty text that was split."""
    return not isinstance(w, tuple) and bool(pd.isna(w)) or isinstance(w, str) and not w.strip()


def _named(s: pd.Series, sep: Optional[str]) -> tuple:
    """(the names of the labels in each row, all labels as they are, a sentence about gaps)."""
    rows, said = [_labels(v, s.name, sep) for v in s], ""
    gaps = sum(any(map(_is_gap, row)) for row in rows)
    if gaps:
        lists = says(gaps, f"list of {s.name}", "hold", f"lists of {s.name}")
        said = f"{lists} a gap, which counts as no label."
        rows = [[w for w in row if not _is_gap(w)] for row in rows]
    every = pd.Series([w for row in rows for w in row], dtype=object, name=s.name)
    return [[name_of(w) for w in row] for row in rows], every, said


class _Mistakes(NamedTuple):
    label: str
    rows: int  # that have it
    missed: int
    added: int


class _Side(NamedTuple):
    """What the rows of one dataset say."""

    metrics: dict
    mistakes: list  # with each label
    wrong: Rows  # that miss a label or have one too many
    odd: list  # what is strange about the labels, in sentences
    rows: int  # that were scored
    wanted: int  # labels that these should have


def _noise(f1: float, wanted: int) -> float:
    """The standard error of an F1 over so many labels."""
    return float(np.sqrt(f1 * (1 - f1) / max(1, wanted)))


class MultilabelQuality(ModelCheck):
    """Several labels per row. Both columns hold lists, or strings that ``sep`` splits."""

    name = "Quality with several labels per row"
    weight = 9
    question = "Does each row get all of its labels, and no others?"
    advice = (
        "Lower the threshold of labels that are often missed, and raise it for labels that are "
        "often added."
    )
    finds_rows = True
    labels = {
        "f1": ("F1 over all labels", "score"),
        "precision": ("Precision", "pct"),
        "recall": ("Recall", "pct"),
        "macro_f1": ("F1, average over labels", "score"),
        "exact_match": ("Rows with exactly the right labels", "pct"),
        "wrong_share": ("Share of yes-or-no decisions that are wrong", "pct"),
    }
    headline = ("f1", "precision", "recall", "macro_f1", "exact_match")  # the metrics shown first
    goal = ("f1", gte)

    def __init__(self, label: str, prediction: str, sep: Optional[str] = None):
        super().__init__()
        if label == prediction:
            raise ValueError("Use different columns for the label and prediction")
        self.label, self.prediction, self.sep = label, prediction, sep

    def default_conditions(self, found):
        limits = [
            Condition("f1", no_worse_than_reference(0.05), WARN),
            Condition("f1", no_worse_than_reference(0.15, errors=3.5), FAIL),
        ]
        # No other check looks at these columns, so their gaps count without a limit too.
        return limits + self._on_most_rows(found, limits, always=[self.rests_on])

    def measure(self, ctx):
        now, old, odd, why = self._one_side(ctx.current), {}, [], ""
        if ctx.reference is not None and not self._lost_columns(ctx.reference):
            try:
                before = self._one_side(ctx.reference)
                same = _noise(now.metrics["f1"], before.wanted)
                noise = of_few_rows(before.metrics["noise.f1"], before.rows, same)
                old, odd = {**before.metrics, "noise.f1": noise}, before.odd
            except (Unavailable, ValueError) as e:  # which tells nothing about the current data
                why = f"The reference has nothing to compare with: {small(str(e))}."
        behind = {side: self._rows(ds) for side, ds in ctx.sides.items()}
        return Measured(
            with_reference(
                {**now.metrics, **behind["current"]}, {**old, **behind.get("reference", {})}
            ),
            now.wrong,
            basis=plural(now.rows, "row"),
            compared=bool(old),
            not_compared=why,
            odd=list(dict.fromkeys([*now.odd, *odd])),
            mistakes=now.mistakes,
        )

    def _rows(self, ds) -> dict:
        """How many rows of one side are behind the scores. Nothing when none has a label."""
        if self._lost_columns(ds) or not ds.df[self.label].notna().any():
            return {}
        return rows_behind(*(ds.df[c].notna().to_numpy() for c in (self.label, self.prediction)))

    def _lost_columns(self, ds) -> list:
        return [c for c in (self.label, self.prediction) if c not in ds.df.columns]

    def _one_side(self, ds) -> _Side:
        lost = self._lost_columns(ds)
        if lost:
            raise lacking("column", f"Columns not found: {lost}")
        both = ds.df[[self.label, self.prediction]]
        df = both.dropna()
        if df.empty:
            raise Unavailable("No rows have both a label and a prediction")
        truth, labels, gaps = _named(df[self.label], self.sep)
        found, answers, more_gaps = _named(df[self.prediction], self.sep)
        twice = [*filter(None, map(about_one_class_twice, (labels, answers)))]
        odd = [gaps, more_gaps, *(twice or [about_two_ways_to_write(labels, answers)])]
        right, said, true, missed, added = (Counter() for _ in range(5))
        exact = np.array([set(t) == set(f) for t, f in zip(truth, found)])
        for t, f in zip(map(set, truth), map(set, found)):
            groups = ((true, t), (said, f), (right, t & f), (missed, t - f), (added, f - t))
            for counter, group in groups:
                counter.update(group)
        names = sorted(set(true) | set(said))
        if not names:
            raise Unavailable("No row has a label")
        overall, each = _scores(right, said, true)
        wrong = missed + added
        metrics = {
            **overall,
            "exact_match": float(exact.mean()),
            "wrong_share": sum(wrong.values()) / (len(truth) * len(names)),
            **each,
            "noise.f1": _noise(overall["f1"], sum(true.values())),
        }
        mistakes = [_Mistakes(k, true[k], missed[k], added[k]) for k in names if wrong[k]]
        rows = self._wrong_rows(np.flatnonzero(both.notna().all(axis=1)), len(ds), truth, found)
        return _Side(metrics, mistakes, rows, odd, len(df), sum(true.values()))

    def _wrong_rows(self, places, size: int, truth: list, found: list) -> Rows:
        """Rows that miss a label or have one too many, with those labels beside them."""
        missed, added = (
            [", ".join(w for w in dict.fromkeys(a) if w not in b) for a, b in zip(one, other)]
            for one, other in ((truth, found), (found, truth))
        )
        wrong = [bool(m or a) for m, a in zip(missed, added)]
        return Rows(
            marked(places[wrong], size),
            first=[self.label, self.prediction],
            beside={
                "Missed": spread_out(missed, places, size),
                "Added by mistake": spread_out(added, places, size),
            },
        )

    def show(self, found):
        metrics, tiles = found.metrics, []
        for k in self.headline:
            label, fmt = self.label_of(k)
            tiles.append(B.item(label, metrics[k], fmt=fmt, ref=metrics.get(f"reference_{k}")))
        each = [
            B.item(k[len("f1.") :], v, ref=metrics.get(f"reference_{k}"))
            for k, v in metrics.items()
            if k.startswith("f1.") and v is not None
        ]
        each.sort(key=lambda i: i["value"])
        summary = f"F1 is {fmt_value(metrics['f1'], 'score')}"
        if found.compared:
            summary += f", against {fmt_value(metrics['reference_f1'], 'score')} on the reference"
        share = fmt_value(metrics["exact_match"], "pct")
        blocks = [
            B.stats(tiles),
            B.bars("F1 by label", each[:25], "score", legend=found.compared),
        ]
        if found.mistakes:
            cols = [("Label", "str"), *((k, "int") for k in ("Rows", "Missed", "Added by mistake"))]
            worst_first = sorted(found.mistakes, key=lambda m: -(m.missed + m.added))
            rows = [list(m) for m in worst_first]
            blocks.append(B.table("Labels with the most mistakes", cols, rows, limit=25))
        summary += f". {share} of rows get exactly the right labels."
        return Shown(
            [
                summary,
                found.not_compared,
                *self._about_gaps(found),
                *(self._about_gaps(found, "reference_") if found.compared else []),
                *found.odd,
            ],
            blocks,
            rows="Rows with a wrong label",
        )
