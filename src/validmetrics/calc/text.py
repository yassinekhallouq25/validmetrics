"""Text columns in numbers, so that they go through the same checks as any other column."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .values import strings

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
