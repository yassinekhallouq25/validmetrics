"""A table, and the role that each of its columns plays."""

from __future__ import annotations

import copy
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from pandas.api.types import is_list_like

from ..calc.kinds import CAT, TEXT, infer_kind
from ..calc.storage import plain, with_columns
from . import mixups


def as_names(columns) -> list:
    """The names of columns, from any kind of list. One name alone counts as a list of one."""
    if columns is None:
        return []
    return list(columns) if is_list_like(columns) else [columns]


class Dataset:
    """A DataFrame plus the role each column plays.

    Whether a column holds numbers, categories, dates or free text is worked out from its
    values. ``cat_features`` and ``text_features`` overrule that.

    Predictions can come from a model passed to ``Suite.run`` or from columns
    that are already in the data (``prediction`` and ``proba``).

    ``proba`` is one column name (probability of the positive class), a dict of
    ``{class: column}``, or a list of columns in sorted class order.

    ``trained_on`` says whether the model learned from these rows. For a reference it matters: a
    model is often nearly perfect on those, so a drop next to them is partly expected and only
    warns. With False, the same drop fails. Without an answer, the checks have to guess.

    ``df`` is what the checks look at. Its numbers and dates are stored as such, also when yours
    came as Python objects. A model gets ``given``, which is your table as you passed it.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        label: Optional[str] = None,
        *,
        features: Optional[Sequence] = None,
        cat_features: Optional[Sequence] = None,
        text_features: Optional[Sequence] = None,
        datetime: Optional[str] = None,
        index: Optional[str] = None,
        prediction: Optional[str] = None,
        proba: Union[str, dict, Sequence, None] = None,
        task: Optional[str] = None,
        name: Optional[str] = None,
        trained_on: Optional[bool] = None,
    ):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Dataset needs a pandas DataFrame, got {type(df).__name__}")
        if df.empty:
            raise ValueError("Dataset is empty")
        if not df.columns.is_unique:
            raise ValueError("Column names must be unique")
        if any(c != c for c in df.columns):  # nan, such as from an empty cell in the first line
            raise ValueError(
                "A column has nan as its name. Give it a real one, or leave it out: "
                "df.loc[:, df.columns.notna()]"
            )
        if task not in (None, "classification", "regression"):
            raise ValueError("task must be 'classification', 'regression' or None")
        if trained_on is not None and not isinstance(trained_on, (bool, np.bool_)):
            raise ValueError("trained_on must be True, False or None")
        mixups.reject_values(
            label=label, prediction=prediction, proba=proba, datetime=datetime, index=index
        )

        self.df, self.given = with_columns(df, {c: plain(df[c]) for c in df.columns}), df
        if df.columns.nlevels > 1:  # such as after a pivot. Then a pair of names is one name
            self.df = self.df.set_axis(df.columns.to_flat_index(), axis=1)
        self.label = label
        self.cat_features = as_names(cat_features)
        self.text_features = as_names(text_features)
        self.datetime = datetime
        self.index = index
        self.prediction = prediction
        self.proba = proba
        self.task = task
        self.name = name
        self.trained_on = None if trained_on is None else bool(trained_on)

        roles = self.role_columns
        self.features = (
            [c for c in df.columns if c not in roles] if features is None else as_names(features)
        )
        self.inputs = self.features  # what the model gets, also when a check looks at fewer
        wanted = [*roles, *self.features, *self.cat_features, *self.text_features]
        missing = [c for c in dict.fromkeys(wanted) if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not found in the data: {missing}")
        mixups.reject_one_name_twice(wanted)
        mixups.reject_two_roles(self._roles(), self.features)

    @property
    def proba_columns(self) -> list:
        """The columns with probabilities, however ``proba`` names them."""
        return as_names(self.proba.values() if isinstance(self.proba, dict) else self.proba)

    @property
    def role_columns(self) -> list:
        """The columns that are no features by default: the label, the ID and so on."""
        return [c for _, c in self._roles()]

    def _roles(self) -> list:
        """(role, column) for each column that is no feature. The answers come first."""
        roles = [("the label", self.label), ("the prediction", self.prediction)]
        roles += [("a probability", c) for c in self.proba_columns]
        roles += [("the datetime", self.datetime), ("the index", self.index)]
        return [(role, c) for role, c in roles if c is not None]

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        return f"Dataset({len(self.df)} rows, {len(self.features)} features, label={self.label!r})"

    def has_values(self, columns: Sequence) -> bool:
        """Whether there is anything at all in these columns."""
        return bool(self.df[list(columns)].notna().any(axis=None))

    def with_df(self, df: pd.DataFrame, given: Optional[pd.DataFrame] = None) -> Dataset:
        """The same roles for another table. ``given`` is what a model gets instead of it."""
        out = copy.copy(self)
        out.df, out.given = df, df if given is None else given
        return out

    def rows(self, which) -> Dataset:
        """The same dataset with only some of its rows: True or False for each, or their places."""
        out, which = copy.copy(self), np.asarray(which)
        out.df, out.given = self.df.iloc[which], self.given.iloc[which]
        return out

    def with_features(self, features: Sequence) -> Dataset:
        """The same data with fewer features to look at. A model still gets all of them."""
        out = copy.copy(self)
        out.features = list(features)
        return out

    def chosen_kind(self, column) -> Optional[str]:
        """What ``cat_features`` and ``text_features`` say about a column."""
        if column in self.cat_features:
            return CAT
        return TEXT if column in self.text_features else None

    def kind(self, column) -> str:
        """How a column is treated: num, cat, text or date. Your own choice comes first."""
        return self.chosen_kind(column) or infer_kind(self.df[column])
