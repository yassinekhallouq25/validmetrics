"""Text columns in numbers, so that they go through the same checks as any other column."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from .values import as_str, strings

LINK = r"(?i:https?://\S+|www\.\S+)"
EMAIL = r"[\w.+-]+@[\w-]+\.[\w.-]+"
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_SENTENCE = re.compile(r"[.!?…。！？]+(?:\s|$)|\n+")
_VOWELS = re.compile(r"[aeiouyà-æè-ïò-öù-ý]+", re.I)

NAMES = (
    "length",
    "words",
    "sentences",
    "average word length",
    "longest word",
    "words per sentence",
    "distinct word share",
    "non-letter share",
    "punctuation share",
    "uppercase share",
    "digit share",
    "reading ease",
)


def _describe(t: str) -> tuple:
    """The descriptors in NAMES for one text."""
    size = len(t)
    words = WORD.findall(t)
    n = len(words)
    sentences = max(1, sum(bool(p.strip()) for p in _SENTENCE.split(t))) if size else 0
    letters = sum(map(str.isalpha, t))
    marks = sum(not c.isalnum() and not c.isspace() for c in t)
    syllables = sum(max(1, len(_VOWELS.findall(w))) for w in words)
    return (
        size,
        n,
        sentences,
        sum(map(len, words)) / n if n else 0.0,
        max(map(len, words)) if n else 0,
        n / sentences if sentences else 0.0,
        len({w.casefold() for w in words}) / n if n else 0.0,
        1 - letters / size if size else 0.0,
        marks / size if size else 0.0,
        sum(map(str.isupper, t)) / letters if letters else 0.0,
        sum(map(str.isdigit, t)) / size if size else 0.0,
        206.835 - 1.015 * n / sentences - 84.6 * syllables / n if n else np.nan,
    )


def describe_text(s: pd.Series) -> pd.DataFrame:
    """One row per text. Missing texts give missing values, not zeros.

    Reading ease is the Flesch formula with estimated syllables; it is only
    meaningful as a comparison between texts in the same language.
    """
    here = s.notna().to_numpy()
    t = strings(s)
    out = pd.DataFrame(np.nan, index=range(len(s)), columns=[*NAMES, "links", "email addresses"])
    if len(t):
        counts = [t.str.count(pattern).to_numpy(dtype=float) for pattern in (LINK, EMAIL)]
        descriptors = np.array([_describe(v) for v in t], dtype=float)
        out.loc[here, :] = np.column_stack([descriptors, *counts])
    out.index = s.index
    return out


def new_format(old: pd.Series, now: pd.Series) -> Optional[tuple]:
    """(a value before, a value now) when IDs or codes are no longer written in the one way they
    had, such as 1234 for 01234. None when nothing changed, or when there was no such way.

    A number that grew by a digit, such as 10000 after 9999, is still the same.
    """
    if pd.api.types.is_numeric_dtype(old) or pd.api.types.is_datetime64_any_dtype(old):
        return None  # a number has no zeros in front that can get lost
    before, after = (as_str(s.dropna().head(20000).astype(object)) for s in (old, now))
    before, after = (pd.Series(v, dtype=object) for v in (before, after))
    if before.nunique() < 50 or len(after) < 20:
        return None
    form = _form(before)
    usual = form.mode()[0]
    if "9" not in usual or (form == usual).mean() < 0.99:
        return None
    new = _form(after)
    longer = (new.str.len() > len(usual)) & (
        _RUN.sub(r"\1", usual) == new.str.replace(_RUN, r"\1", regex=True)
    )
    other = after[(new != usual) & ~longer]
    if len(other) < 0.1 * len(after):
        return None
    return str(before[form == usual].iloc[0]), str(other.iloc[0])


_RUN = re.compile(r"(.)\1+")


def _form(t: pd.Series) -> pd.Series:
    """How each value is written: AA-9999 for DE-0042."""
    return t.str.replace(r"\d", "9", regex=True).str.replace(r"[^\W\d_]", "A", regex=True)
