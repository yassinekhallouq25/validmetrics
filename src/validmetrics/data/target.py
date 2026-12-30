"""What is predicted: classes or numbers, and which classes there are."""

from __future__ import annotations

import warnings
from functools import cached_property
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_list_like
from sklearn.base import is_regressor

from ..calc.storage import plain
from ..calc.values import (
    as_str,
    counted_from,
    distinct,
    has_decimals,
    in_order,
    is_number,
    long_start,
)
from . import mixups
from .dataset import Dataset

MOST = 20  # up to so many different whole numbers are taken as classes


class Target:
    """Worked out once, from the datasets and the model.

    task:    'classification' or 'regression', or None when nothing tells
    doubts:  sentences for the reader, such as when the task is only a guess
    classes: their names as strings, with the positive one last when there are two. When the model
             tells which ones it has learned, only those, because a label can hold others
    start:   what ``comparable`` takes away from amounts. It is 0, but for whole numbers so long
             that a float would lose their last digits, and with them small errors
    """

    def __init__(self, sides: Dict[str, Dataset], model: Any = None, positive=None):
        """sides:    {"current": Dataset}, and "reference" when there is one
        positive: the positive class of two
        """
        mixups.reject_two_tasks(sides)
        self._sides, self._model, self._positive = list(sides.values()), model, positive
        self._labels, self._predictions = self._values("label"), self._values("prediction")
        self.doubts: list = []
        self.start = 0
        self.task = self._infer_task()
        if self.task == "classification":
            self.doubts += filter(None, map(mixups.about_one_class_twice, self._labels))
        elif self.task == "regression":
            self.doubts += mixups.about_odd_amounts(sides)
            self.start = long_start(*map(_read, self._labels or self._predictions))
            self.doubts += filter(None, map(mixups.about_long_amounts, self._labels))

    def _values(self, role: str) -> list:
        """What this column holds in each dataset. A new batch often has no labels yet."""
        named = [(ds, getattr(ds, role)) for ds in self._sides]
        found = [ds.df[c].dropna() for ds, c in named if c is not None]
        return [y for y in found if len(y)]

    # ---- classes or numbers? ----

    def _infer_task(self) -> Optional[str]:
        known, stored = self._from_model(), bool(self._predictions)
        if self._model is not None and not known and not stored:
            self._predictions = self._some_answers()
        labels, predictions = self._labels, self._predictions
        said = next((ds.task for ds in self._sides if ds.task), None)
        task = said or known or self._from_values(labels, predictions)
        if task == "regression":
            mixups.reject_words([*labels, *predictions])
        if task == "classification" and labels:
            if any(map(has_decimals, predictions)):
                mixups.reject_signs(labels)
            mixups.reject_decimals(labels, predictions, stored)
            if not is_list_like(labels[0].iloc[0]):  # as with several labels per row
                answers = {*self.named([*_names(predictions)])} or {*self.learned}
                mixups.reject_other_names(self._in_label, answers, sum(map(len, labels)))
        return task

    def _from_model(self) -> Optional[str]:
        """What a model of a known kind predicts. Probabilities in the data are for classes too."""
        if classes_of(self._model) is not None:
            return "classification"
        if hasattr(self._model, "predict_proba") or any(ds.proba_columns for ds in self._sides):
            return "classification"
        return "regression" if _is_regressor(self._model) else None

    def _from_values(self, labels: list, predictions: list) -> Optional[str]:
        """Numbers with decimals are amounts, and names are classes. In between is a doubt."""
        if not labels and not predictions:
            return None
        if not all(map(is_number, [*labels, *predictions])):
            many = (y for y in labels if distinct(y) > MOST)
            self.doubts += filter(None, map(mixups.about_numbers_as_text, many))
            return "classification"
        if any(map(has_decimals, labels or predictions)):
            return "regression"
        n = pd.concat(labels or predictions).nunique()
        if n > MOST or n > 2 and any(map(has_decimals, predictions)):
            return "regression"
        if n > 2:
            columns = (c for ds in self._sides for c in (ds.label, ds.prediction))
            name = next((c for c in columns if c is not None), "The prediction")
            self.doubts.append(
                f"{name} holds {n} different whole numbers, which are taken as classes. If they "
                'are amounts, say task="regression". With task="classification", this note goes '
                "away."
            )
        return "classification"

    def _some_answers(self) -> list:
        """What a model of an unknown kind says about the first rows. Nothing, if it has no answer
        for any of them."""
        ds = self._sides[0]
        some = ds.given[ds.inputs].head(200)
        try:
            said = one_per_row(self._model.predict(some))
        except Exception:
            said = np.array([])
        if len(said) < len(some):  # each check that needs the model will tell
            return []
        said = pd.Series(said)
        stored = plain(said)  # as in a dataset: amounts with None among them are still amounts
        said = (said if stored is None else stored).dropna()
        return [said] if len(said) else []

    # ---- labels and predictions in one form ----

    def comparable(self, values) -> np.ndarray:
        """Labels or predictions: classes as strings, or numbers less ``start``."""
        if self.task == "classification":
            return self.named(np.ravel(values))
        s = values if isinstance(values, pd.Series) else pd.Series(np.ravel(values))
        return counted_from(s, self.start)

    def usable(self, labels: pd.Series) -> np.ndarray:
        """True for each label that can be used. An amount has to be a finite number."""
        if self.task == "regression":
            return np.isfinite(self.comparable(labels))
        return labels.notna().to_numpy()

    def named(self, values) -> np.ndarray:
        """Classes as strings, written as in the label."""
        names, same = as_str(values), self._same
        return np.array([same.get(v, v) for v in names], dtype=object) if same else names

    @cached_property
    def _in_label(self) -> set:
        """The classes that the label has."""
        return _names(self._labels)

    @cached_property
    def _same(self) -> dict:
        """What stands for a class of the label: True for 1, or 1 for True."""
        yes_no, numbers = ("True", "False"), ("1", "0")
        for known, other in ((numbers, yes_no), (yes_no, numbers)):
            if self._in_label and self._in_label <= {*known}:
                return dict(zip(other, known))
        return {}

    # ---- the classes ----

    @cached_property
    def classes(self) -> list:
        found = self.learned or self._find_classes()
        if self._positive is None or len(found) != 2:
            return found
        pos = self.named([self._positive])[0]
        if pos not in found:
            raise ValueError(f"positive class {self._positive!r} is not one of {found}")
        return [c for c in found if c != pos] + [pos]

    @cached_property
    def learned(self) -> list:
        """The classes that the model can predict, if it or its probabilities tell."""
        if self._told:
            return self._told
        said = {*self.named([*_names(self._predictions)])}  # of two, when there is a single column
        return in_order(said) if self._single and len(said) == 2 else []

    @cached_property
    def _told(self) -> list:
        """The same from their names alone, without a look at the predictions."""
        own = classes_of(self._model)
        if own is not None and np.ndim(own) == 1:
            return list(self.named(own))
        return in_order(
            {*self.named([c for ds in self._sides if isinstance(ds.proba, dict) for c in ds.proba])}
        )

    @property
    def expected(self) -> set:
        """The classes that the label has or the model tells. Any other prediction is odd."""
        return self._in_label | {*self._told}

    @property
    def _single(self) -> bool:
        """Whether one column holds the probability of the positive class."""
        return any(len(ds.proba_columns) == 1 for ds in self._sides)

    def _find_classes(self) -> list:
        found = self._in_label | {*self.named([*_names(self._predictions)])}
        return self._two_classes(found) if len(found) < 2 and self._single else in_order(found)

    def _two_classes(self, found: set) -> list:
        """One column of probabilities means two classes, even if the data shows fewer."""
        if self._positive is None:
            return [*found] or ["0", "1"]
        pos = self.named([self._positive])[0]
        return [*(found - {pos} or {f"not {pos}"}), pos]


def one_per_row(said: Any) -> np.ndarray:
    """What ``predict`` returned. The gaps in a list stay gaps: between texts, numpy would make the
    text 'nan' of them."""
    return np.asarray(said, dtype=object if isinstance(said, (list, tuple)) else None).ravel()


def classes_of(model: Any) -> Any:
    """The classes that a model has learned, or None. One of CatBoost that learned a number has an
    empty list of them."""
    own = getattr(model, "classes_", None)
    return None if own is None or not len(own) else own


def _read(s: pd.Series) -> pd.Series:
    """Amounts as numbers, also when they came as text."""
    return s if is_number(s) else pd.to_numeric(s, errors="coerce")


def _names(columns: list) -> set:
    """The classes in these columns, as strings."""
    found: set = set()
    for values in columns:
        try:
            values = values.unique()
        except TypeError:  # lists, as with several labels per row
            pass
        found.update(as_str(values))
    return found


def _is_regressor(model: Any) -> bool:
    """Whether scikit-learn takes it for one. About models of others, some of its versions raise an
    error and some give a warning."""
    if model is None:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return is_regressor(model)
        except Exception:
            return False
