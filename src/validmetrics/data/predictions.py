"""What the model said about each row: from the model itself, or from columns in the data."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from ..calc.scores import Chances, Scored
from ..calc.values import counted_back, in_order
from ..errors import Unavailable, lacking
from ..wording import some
from . import mixups
from .dataset import Dataset
from .target import Target, classes_of, one_per_row

# So many of the rows speak for all of them. ``MissingPredictions`` fails below that too.
NEARLY_ALL = 0.95


class Predictions:
    """The predictions for both datasets. The model runs once for each of them."""

    def __init__(self, sides: dict, model: Any, target: Target, threshold: Optional[float]):
        """sides: {"current": Dataset}, and "reference" when there is one"""
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be from 0 to 1")
        self._sides, self._model, self._target = sides, model, target
        self.threshold = threshold
        self._raw: dict = {}
        self._given: dict = {}
        self._rebuilt: dict = {}
        self._tied: dict = {}
        self._truth: dict = {}
        self._scored: dict = {}
        self._chances: dict = {}

    def check(self) -> list:
        """Stop when the columns with probabilities hold something else. When they seem to belong to
        another class, return that as a sentence."""
        sides = [ds for ds in self._sides.values() if ds.proba_columns]
        if self._target.task != "classification" or not sides:
            return []
        by_label, by_prediction = [], []
        for ds in sides:
            self._read(ds, ds.proba_columns)
            if ds.prediction is not None:
                by_prediction.append(self._about_another_class(ds, ds.prediction))
            elif ds.label is not None:
                by_label.append(self._about_another_class(ds, ds.label))
        # A label that disagrees in one dataset only can also mean that the model is bad.
        found = [*filter(None, by_prediction), *(by_label if all(by_label) else [])]
        return found[:1]

    def known(self, which: str = "current") -> bool:
        """Whether there are any for this dataset."""
        ds = self._sides.get(which)
        if ds is None:
            return False
        return self._model is not None or ds.prediction is not None or ds.proba is not None

    def raw(self, which: str = "current") -> tuple:
        """(predictions, probabilities or None) for every row, labelled or not. Where there is no
        prediction, that is None for classes and nan for amounts."""
        pred, proba, _ = self._every_row(which)
        return counted_back(pred, self._target.start), proba

    def there(self, which: str = "current") -> np.ndarray:
        """True for each row that has a prediction."""
        return self._every_row(which)[2]

    def as_given(self, which: str = "current") -> Optional[np.ndarray]:
        """The probabilities before rounded ones were made to add up to 1."""
        self._every_row(which)
        return self._given[which]

    def rebuilt(self, which: str = "current") -> np.ndarray:
        """True for each row whose probabilities don't add up to 1 as you gave them."""
        self._every_row(which)
        return self._rebuilt[which]

    def tied(self, which: str = "current") -> np.ndarray:
        """True for each row where several classes are the most likely one. The first one counts,
        unless every class is as likely as the others: such a row has no prediction."""
        self._every_row(which)
        return self._tied[which]

    def with_proba(self, which: str = "current") -> np.ndarray:
        """True for each row that has probabilities."""
        pred, proba, _ = self._every_row(which)
        return np.zeros(len(pred), dtype=bool) if proba is None else np.isfinite(proba).all(axis=1)

    def mostly_with_proba(self, which: str = "current") -> bool:
        """Whether nearly all predictions come with probabilities. A few of them say less about
        this dataset than the classes do."""
        there = self.there(which)
        return bool(there.any() and self.with_proba(which)[there].mean() >= NEARLY_ALL)

    def scored(self, which: str = "current") -> Scored:
        """The rows with both a label and a prediction, for F1, accuracy and the like."""
        if which not in self._scored:
            (y, known), (pred, proba, there) = self._labels(which), self._every_row(which)
            keep = known & there
            if not keep.any():
                raise Unavailable("No rows have both a label and a prediction")
            some = None if proba is None else proba[keep]
            scored = Scored(y[keep], pred[keep], some, self._target.start)
            self._scored[which] = scored, keep
        return self._scored[which][0]

    def kept(self, which: str = "current") -> np.ndarray:
        """True for each row that ``scored`` returns."""
        self.scored(which)
        return self._scored[which][1]

    def chances(self, which: str = "current") -> Chances:
        """The rows with both a label and probabilities, for ROC AUC, log loss and the like."""
        if which not in self._chances:
            (y, known), (_, proba, _) = self._labels(which), self._every_row(which)
            if proba is None:
                raise Unavailable("Needs predicted probabilities")
            keep = known & self.with_proba(which)
            if not keep.any():
                raise Unavailable("No rows have both a label and a probability")
            self._chances[which] = Chances(y[keep], proba[keep])
        return self._chances[which]

    def with_model(self, model: Any) -> Predictions:
        """The same for another model with the same classes, such as this one after fewer rounds."""
        return Predictions(self._sides, model, self._target, self.threshold)

    def answers(self, table: pd.DataFrame) -> tuple:
        """What the model says for these rows, at your threshold if you set one: (predictions, True
        for the rows that have one)."""
        if self.threshold is None:
            return self.in_one_form(self._said_by_model(table))
        given = self._from_model(table)
        proba = None if given is None else mixups.corrected(given)[0]
        return self.in_one_form(self._decided(proba), proba)

    def in_one_form(self, said: Any, made_from: Optional[np.ndarray] = None) -> tuple:
        """(predictions as classes or numbers, True for the rows that have one). All of them go
        through here, wherever they come from, so that nothing takes a gap for an answer.

        made_from: the probabilities that decided. A row without them has no prediction either
        """
        classify, said = self._target.task == "classification", np.ravel(said)
        there, pred = ~np.asarray(pd.isna(said), dtype=bool), self._target.comparable(said)
        if not classify:
            there &= np.isfinite(pred)
        if made_from is not None:
            there &= np.isfinite(made_from).all(axis=1)
        return np.where(there, pred, None if classify else np.nan), there

    # ---- one dataset ----

    def _side(self, which: str) -> Dataset:
        ds = self._sides.get(which)
        if ds is None:
            raise Unavailable("Needs a reference dataset")
        return ds

    def _every_row(self, which: str) -> tuple:
        """(predictions, probabilities or None, True for the rows that have a prediction)."""
        if which not in self._raw:
            ds = self._side(which)
            if not self.known(which):
                raise Unavailable("Needs a model or a prediction column")
            table = None if self._model is None else ds.given[ds.inputs]
            given, proba, made_from = None, None, None
            if self._target.task == "classification":
                given = self._from_model(table) if ds.proba is None else self._from_columns(ds)
            rebuilt = tied = np.zeros(len(ds), dtype=bool)
            if given is not None:
                proba, rebuilt = mixups.corrected(given)
            if self.threshold is not None:
                said, made_from = self._decided(proba), proba
            elif ds.prediction is not None:
                stored = ds.df[ds.prediction]  # numpy would make floats of whole numbers and gaps
                said = (stored.astype(object) if self._target.start else stored).to_numpy()
            elif self._model is not None:
                said = self._said_by_model(table)
            else:
                classes = np.array(self._target.classes, dtype=object)
                said, none = classes[proba.argmax(axis=1)], mixups.tells_no_class(proba)
                made_from = np.where(none[:, None], np.nan, proba)
                if len(classes) > 2:
                    top = proba.max(axis=1, keepdims=True)
                    tied = (proba >= top - 1e-12).sum(axis=1) > 1
            pred, there = self.in_one_form(said, made_from)
            self._raw[which], self._given[which] = (pred, proba, there), given
            self._rebuilt[which], self._tied[which] = rebuilt, tied
        return self._raw[which]

    def _labels(self, which: str) -> tuple:
        """(the label of every row, True for the rows with one that can be used)."""
        if which not in self._truth:
            ds = self._side(which)
            if ds.label is None:
                raise Unavailable("Needs a label column")
            y = ds.df[ds.label]
            self._truth[which] = self._target.comparable(y), self._target.usable(y)
        return self._truth[which]

    # ---- probabilities, with one column per class in the order of ``Target.classes`` ----

    def _decided(self, proba: Optional[np.ndarray]) -> np.ndarray:
        """Classes from probabilities, at your threshold."""
        classes = self._target.classes
        if self._target.task != "classification" or len(classes) != 2:
            raise ValueError("threshold only works with two classes")
        if proba is None:
            raise ValueError("threshold needs probabilities: proba= or a model with predict_proba")
        yes = mixups.reaches(proba[:, 1], self.threshold)
        return np.array(classes, dtype=object)[yes.astype(int)]

    def _ask(self, method: str, table: pd.DataFrame) -> Any:
        """What the model answers. When it can't, the error tells what it was given."""
        try:
            return getattr(self._model, method)(table)
        except Exception as e:
            given = f"a DataFrame with {some(table.columns)}"
            # Such as a server that can't be reached, which has nothing to do with the data.
            what = "" if isinstance(e, (OSError, MemoryError)) else "answers"
            raise lacking(what, f"{method} failed on {given}: {type(e).__name__}: {e}") from e

    def _said_by_model(self, table: pd.DataFrame) -> np.ndarray:
        said = one_per_row(self._ask("predict", table))
        if len(said) != len(table):
            raise ValueError(f"predict returned {len(said):,} values for {len(table):,} rows")
        return said

    def _from_model(self, table: pd.DataFrame) -> Optional[np.ndarray]:
        classes = self._target.classes
        if self._model is None or not hasattr(self._model, "predict_proba"):
            return None
        p = _as_floats(self._ask("predict_proba", table))
        known = classes_of(self._model)
        own = in_order(classes) if known is None else list(self._target.named(known))
        if p.size == len(table) and len(own) == 2:  # only that of the second class
            own = classes if known is None else own
            p = p.ravel()
            rest = 1 - p
            if own[0] == classes[1]:  # the positive class is the one that is left over
                rest = mixups.left_over(p)
                p = 1 - rest
            p = np.column_stack([rest, p])
        if p.shape != (len(table), len(own)):
            wanted = f"{len(table):,} rows and one column for each of {own}"
            raise ValueError(f"predict_proba returned the shape {p.shape}, not {wanted}")
        p = mixups.as_probabilities(p, "What predict_proba returned")
        return p[:, [own.index(c) for c in classes]]

    def _from_columns(self, ds: Dataset) -> np.ndarray:
        by_class = self._by_class(ds)
        if len(by_class) == 1:
            p = self._read(ds, [*by_class.values()])[:, 0]
            return np.column_stack([1 - p, p])
        return self._read(ds, [by_class[c] for c in self._target.classes])

    def _by_class(self, ds: Dataset) -> dict:
        """{class: its column}. A single column is that of the positive one of two."""
        classes, columns = self._target.classes, ds.proba_columns
        if isinstance(ds.proba, dict):
            named = dict(zip(self._target.named(list(ds.proba)), columns))
            lost = [c for c in classes if c not in named]
            if lost:
                raise ValueError(f"proba has no column for classes {lost}")
            return {c: named[c] for c in classes}
        if len(columns) == 1:
            if len(classes) != 2:
                hint = " Name the positive one with positive=." if len(classes) == 1 else ""
                raise ValueError(f"A single proba column needs two classes, not {classes}.{hint}")
            return {classes[1]: columns[0]}
        if len(columns) != len(classes):
            raise ValueError(
                f"proba lists {len(columns)} columns for {len(classes)} classes. "
                "To name them, pass a dict: proba={class: column}"
            )
        return dict(zip(in_order(classes), columns))

    def _about_another_class(self, ds: Dataset, by) -> str:
        """What to say when the probability of a class is lower where that class is predicted, or
        where it is the label. ``by`` is that column. Otherwise empty."""
        try:
            by_class = self._by_class(ds)
        except ValueError:  # a batch with too few classes. Each check that needs them will tell
            return ""
        for name, column in by_class.items():
            p = _as_floats(ds.df[column])
            there = ds.df[by].notna().to_numpy() & np.isfinite(p)
            if mixups.of_another_class(p[there], self._target.comparable(ds.df[by][there]) == name):
                classes = self._target.classes
                return mixups.about_another_class(column, name, by, ds.proba, classes)
        return ""

    @staticmethod
    def _read(ds: Dataset, columns: list) -> np.ndarray:
        name = f"The probability column{'s' if len(columns) > 1 else ''}"
        name += f" of {ds.name} " if ds.name else " "
        name += ", ".join(map(repr, columns[:5])) + (" and others" if len(columns) > 5 else "")
        try:
            p = _as_floats(ds.df[columns])
        except (TypeError, ValueError):
            raise ValueError(f"{name} should hold numbers from 0 to 1, and no text") from None
        return mixups.as_probabilities(p, name)


def _as_floats(probabilities: Any) -> np.ndarray:
    """With nan for any kind of gap. numpy can't read the one of pandas."""
    p = np.asarray(probabilities)
    return np.where(pd.isna(p), np.nan, p).astype(float, copy=False)
