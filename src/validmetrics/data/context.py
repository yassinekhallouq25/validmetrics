"""All that a check can measure, in one place."""

from __future__ import annotations

import copy
import warnings
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ..calc.dates import read_alike
from ..calc.storage import alike, with_columns, yes_as_one
from ..errors import Unavailable
from ..wording import Names
from .dataset import Dataset
from .frames import Frames
from .mixups import about_forgotten_roles, about_row_numbers, about_swapped_sides
from .predictions import Predictions
from .target import Target


class Context:
    """The two datasets, the model and your settings, with what follows from them.

    current, reference: the datasets. A check on one dataset has no reference
    kinds:       {feature: how to treat it}
    task:        'classification' or 'regression', with ``classes`` for the first
    predictions: what the model said about each row
    frames:      the features ready for analysis

    Each part is worked out when a check first asks for it, and then kept.
    """

    def __init__(
        self,
        current: Dataset,
        reference: Optional[Dataset] = None,
        model: Any = None,
        seed: int = 0,
        positive=None,
        threshold: Optional[float] = None,
        examples: bool = True,
    ):
        if reference is not None:
            current, reference = _dated_alike(current, reference)
        self._by_itself = current
        if reference is not None:
            current, reference = _stored_alike(current, reference)
        self.current, self.reference, self.model = current, reference, model
        self.seed, self.positive = seed, positive
        self.examples = examples  # whether the report may show rows of the data
        base = reference or current
        # The reference decides column types, so both sides are always compared alike. Only your own
        # choice for the current data comes before what the reference looks like.
        self.kinds = {
            c: base.chosen_kind(c) or current.chosen_kind(c) or base.kind(c) for c in base.features
        }
        for c in current.features:
            self.kinds.setdefault(c, current.kind(c))
        self.target = Target(self.sides, model, positive)
        self.predictions = Predictions(self.sides, model, self.target, threshold)
        self.frames = Frames(self.sides, self.kinds)
        self.doubts: list = []  # about the input, as sentences
        self._alone: Optional[Context] = None

    @classmethod
    def of(cls, current, reference=None, model: Any = None, *settings) -> Context:
        """From datasets or plain tables. Says so when something about them looks wrong."""
        current, reference = _as_dataset(current), _as_dataset(reference)
        ctx = cls(current, reference, model, *settings)
        found = [*about_swapped_sides(ctx.sides), *ctx.target.doubts, *ctx.predictions.check()]
        found += about_forgotten_roles(ctx.sides, model)
        found += about_row_numbers(ctx.sides)
        ctx.doubts = [*dict.fromkeys(found)]
        for text in ctx.doubts:
            warnings.warn(text, stacklevel=3)
        return ctx

    # ---- the same inputs, seen in another way ----

    def alone(self) -> Context:
        """The current data by itself: nothing in it depends on whether there is a reference."""
        if self.reference is None:
            return self
        if self._alone is None:
            settings = (self.seed, self.positive, self.threshold, self.examples)
            self._alone = Context(self._by_itself, None, self.model, *settings)
            self._alone.frames.texts = self.frames.texts
        return self._alone

    def narrowed(self, only: Sequence, ignored: Sequence) -> Context:
        """With fewer features to look at. The model still gets all of them."""
        for c in only:
            if c not in self.kinds:
                raise ValueError(f"{c!r} is not a feature")
        for c in ignored:  # one that is no feature has nothing to leave out, so only typos matter
            if not any(c in ds.df for ds in self.sides.values()):
                raise ValueError(f"{c!r} is not a column")

        def fewer(ds):
            keep = [c for c in ds.features if (not only or c in only) and c not in ignored]
            return ds.with_features(keep)

        out = copy.copy(self)
        out.current, out._by_itself = fewer(self.current), fewer(self._by_itself)
        out.reference = None if self.reference is None else fewer(self.reference)
        kept = {c for ds in out.sides.values() for c in ds.features}
        out.kinds = {c: kind for c, kind in self.kinds.items() if c in kept}
        out.frames = Frames(out.sides, out.kinds, self.frames.texts)
        out._alone = None
        return out

    def with_data(self, current: Dataset, reference: Optional[Dataset]) -> Context:
        """Other rows of the same tables. Column types, the task and the classes stay the same."""
        out = copy.copy(self)
        out.current, out.reference, out._by_itself = current, reference, current
        out.predictions = Predictions(out.sides, self.model, self.target, self.threshold)
        out.frames = Frames(out.sides, self.kinds)
        out._alone = None
        return out

    def with_model(self, model: Any) -> Context:
        """The same data with another model."""
        out = copy.copy(self)
        out.model = model
        out.target = Target(self.sides, model, self.positive)
        out.predictions = Predictions(self.sides, model, out.target, self.threshold)
        out._alone = None
        return out

    # ---- shortcuts ----

    @property
    def sides(self) -> dict:
        """The datasets by the name of their side: 'current', and 'reference' if there is one."""
        both = {"current": self.current, "reference": self.reference}
        return {k: ds for k, ds in both.items() if ds is not None}

    @property
    def task(self) -> Optional[str]:
        return self.target.task

    @property
    def classes(self) -> list:
        return self.target.classes

    @property
    def threshold(self) -> Optional[float]:
        return self.predictions.threshold

    @property
    def label(self):
        return self.current.label

    @property
    def names(self) -> Names:
        """What to call the two datasets."""
        return Names(self.current.name, self.reference.name if self.reference else None)

    @property
    def shared_features(self) -> list:
        """The features that all datasets have."""
        known = set(self.reference.features) if self.reference else set(self.current.features)
        return [c for c in self.current.features if c in known]

    def features_of(self, *kinds) -> list:
        """Those of these kinds."""
        return [c for c in self.shared_features if self.kinds[c] in kinds]

    def side(self, which: str) -> Dataset:
        if which not in self.sides:
            raise Unavailable("Needs a reference dataset")
        return self.sides[which]

    def has_label(self, which: str = "current") -> np.ndarray:
        """True for each row of one side with a label that can be used."""
        ds = self.side(which)
        return self.target.usable(ds.df[ds.label])

    def no_label(self, which: str = "current") -> np.ndarray:
        """True for each row of one side without any label. One that can't be used, such as an
        infinite amount, is neither here nor in ``has_label``."""
        ds = self.side(which)
        return ds.df[ds.label].isna().to_numpy()

    def labelled(self, which: str = "current") -> pd.DataFrame:
        """The rows of one side with a label that can be used."""
        df = self.side(which).df[self.has_label(which)]
        if df.empty:
            where = "" if which == "current" else " of the reference"
            odd = "" if self.no_label(which).all() else " that can be used"
            raise Unavailable(f"No row{where} has a label{odd}")
        return df

    def inputs(self, which: str = "current", labelled: bool = False) -> pd.DataFrame:
        """What the model gets for each row of one side, or for each in ``labelled``."""
        ds = self.side(which)
        table = ds.given[ds.inputs]
        return table[self.has_label(which)] if labelled else table

    def sample(self, df: pd.DataFrame, n: int) -> pd.DataFrame:
        """At most n random rows, the same ones for tables of the same length."""
        return df if len(df) <= n else df.sample(n, random_state=self.seed)


def _stored_alike(current: Dataset, reference: Dataset) -> tuple:
    """Both datasets, with the same value stored the same way on both sides.

    What is scored, or tells rows apart, keeps every digit. Otherwise a reference could change how
    good the current predictions are, or which IDs there are. Only True becomes 1 there.
    """
    now, old = current.df, reference.df
    exact = {*current.role_columns, *reference.role_columns}
    ours, theirs = {}, {}
    for c in now.columns:
        if c in old.columns and c not in exact:
            ours[c], theirs[c] = alike(now[c], old[c]), alike(old[c], now[c])
    for role in ("label", "prediction"):
        c, d = getattr(current, role), getattr(reference, role)
        if c is not None and d is not None:
            ours[c], theirs[d] = yes_as_one(now[c], old[d]), yes_as_one(old[d], now[c])
    return (
        current.with_df(with_columns(now, ours), current.given),
        reference.with_df(with_columns(old, theirs), reference.given),
    )


def _dated_alike(current: Dataset, reference: Dataset) -> tuple:
    """Both datasets, with 04/01/2024 the same day on both sides. The model still gets the text."""
    now, old = current.df, reference.df
    pairs = {c: c for c in now.columns if c in old.columns}
    if current.datetime is not None and reference.datetime is not None:
        pairs[current.datetime] = reference.datetime
    ours, theirs = {}, {}
    for c, d in pairs.items():
        ours[c], theirs[d] = read_alike(now[c], old[d])
    return (
        current.with_df(with_columns(now, ours), current.given),
        reference.with_df(with_columns(old, theirs), reference.given),
    )


def _as_dataset(d) -> Optional[Dataset]:
    return d if d is None or isinstance(d, Dataset) else Dataset(d)
