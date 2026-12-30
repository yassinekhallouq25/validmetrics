"""The features ready for analysis: numbers that describe a text take the place of the text."""

from __future__ import annotations

from itertools import chain, count
from typing import Any, Optional

import pandas as pd

from ..calc.kinds import CAT, NUM, TEXT, infer_kind
from ..calc.storage import like_known
from ..calc.text import describe_text
from ..errors import Unavailable


class Frames:
    """The features of both datasets as numbers and categories. Dates are left out.

    A number of the current data that is only a rounding step away from one of the reference counts
    as that one, so that it is no drift and no new category.
    """

    def __init__(self, sides: dict, kinds: dict, texts: Optional[dict] = None):
        """sides: {"current": Dataset}, and "reference" when there is one
        kinds:    how to treat each feature
        texts:    where to keep the descriptions of texts, to share them with other frames
        """
        self._sides, self._feature_kinds = sides, kinds
        self.texts = {} if texts is None else texts
        self._tables: dict = {}
        self._kinds: Optional[dict] = None
        self._shared: Optional[list] = None

    def of(self, which: str = "current") -> pd.DataFrame:
        """The table of one dataset."""
        if which not in self._sides:
            raise Unavailable("Needs a reference dataset")
        if which not in self._tables:
            ds, parts = self._sides[which], []
            for c in ds.features:
                kind = self._feature_kinds.get(c)
                if kind in (NUM, CAT):
                    parts.append(self._as_known(which, c))
                elif kind == TEXT:
                    parts.append(self._described(which, c))
            empty = pd.DataFrame(index=ds.df.index)
            self._tables[which] = pd.concat(parts, axis=1) if parts else empty
        return self._tables[which]

    def _as_known(self, which: str, column) -> pd.DataFrame:
        """One column as it is, but for steps of rounding away from the reference."""
        s, known = self._sides[which].df[column], self._sides.get("reference")
        if which == "current" and known is not None and column in known.df:
            near = like_known(s, known.df[column])
            s = s if near is None else near
        return s.to_frame(column)

    @property
    def prefixes(self) -> dict:
        """{text feature: how the names of the numbers that describe it start}, such as 'note: '
        for 'note: length'. When you have columns that start like this, it is 'note: text ', and
        then 'note: text 2 ' and so on. So none of these names is ever that of a column of yours,
        or of a number about another text."""
        if self._prefixes is None:
            yours, self._prefixes = {str(c) for ds in self._sides.values() for c in ds.df}, {}
            for column in (c for c, kind in self._feature_kinds.items() if kind == TEXT):
                tries = chain(["", "text "], (f"text {k} " for k in count(2)))
                starts = (f"{column}: {more}" for more in tries)
                self._prefixes[column] = next(
                    start for start in starts if not any(c.startswith(start) for c in yours)
                )
        return self._prefixes

    def _described(self, which: str, column) -> pd.DataFrame:
        """The numbers that describe a text column, such as 'note: length'. When you have columns
        that start like this, it is 'note: text length'."""
        yours = (str(c) for ds in self._sides.values() for c in ds.df)
        prefix = f"{column}: "
        prefix += "text " if any(c.startswith(prefix) for c in yours) else ""
        key = (which, column, prefix)
        if key not in self.texts:
            self.texts[key] = describe_text(self._sides[which].df[column]).add_prefix(prefix)
        return self.texts[key]

    @property
    def kinds(self) -> dict:
        """How to treat each column. Both datasets go by the reference."""
        if self._kinds is None:
            known = self._feature_kinds
            base = self.of("reference" if "reference" in self._sides else "current")
            self._kinds = {c: known.get(c) or infer_kind(base[c]) for c in base.columns}
            for c in self.of("current").columns:
                self._kinds.setdefault(c, known.get(c, NUM))
        return self._kinds

    def columns(self, *kinds) -> list:
        """The columns that all datasets have, of these kinds. One without any value is none."""
        if self._shared is None:
            sides = [self.of(which) for which in self._sides]
            self._shared = [
                c
                for c in self.of("current")
                if all(c in df for df in sides) and any(df[c].notna().any() for df in sides)
            ]
        return [c for c in self._shared if self.kinds[c] in (kinds or (NUM, CAT))]

    def base(self, column) -> Any:
        """The feature that a column belongs to."""
        if column in self._feature_kinds:
            return column
        texts = (c for c, kind in self._feature_kinds.items() if kind == TEXT)
        found = (c for c in texts if str(column).startswith(f"{c}: "))
        return max(found, key=lambda c: len(str(c)), default=column)  # 'a: b' before 'a'

    def aspect(self, column) -> str:
        """'Length: ' for the column 'note: length', and nothing for a plain feature."""
        base = self.base(column)
        return "" if column == base else str(column)[len(str(base)) + 2 :].capitalize() + ": "
