"""Whether two values are spellings of the same category."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import pandas as pd

_SIGNS = r"_\-.,'\"/()"  # what people put between words, or leave out
_BETWEEN = re.compile(rf"[\s{_SIGNS}]+")
_ACCENTS = 200  # the class of a mark in Unicode. Below are those that make another letter, as in バ


def spelling(value: str) -> str:
    """The same for all spellings of a category: 'New York', 'new-york' and 'NEW YORK '.

    What makes another category stays: 1.5 is not 15, -5 is not 5, and the grade A- is not A.
    """
    marks = unicodedata.normalize("NFKD", value)
    letters = "".join(ch for ch in marks if unicodedata.combining(ch) < _ACCENTS)
    text = " ".join(letters.casefold().split())
    if not any(map(str.isalpha, text)):
        return text or value  # a number or a sign, where every character counts
    return _BETWEEN.sub(_what_counts, text)


def _what_counts(between: re.Match) -> str:
    """What to keep of the characters between two words, or at an end."""
    signs, text = between.group(), between.string
    before, after = text[: between.start()][-1:], text[between.end() :][:1]
    if before.isdigit() and after.isdigit():
        return signs.strip() or " "
    if "-" in signs and not (before and after):
        return "-"
    begins_a_number = after.isdigit() and (not before or signs[-2:-1].isspace())
    return signs[-1] if begins_a_number and signs[-1] in "-.," else ""


def surely_the_same(spellings: Iterable[str]) -> bool:
    """Whether spellings of one category can't mean two things in any column.

    They have to be the same words, in upper or lower case and with other spaces or signs between
    them. All else can make another category: a space or a sign beside a digit (A15, A 15 and A-15),
    an accent ('valide' and 'validé'), two words written as one ('West Side' and 'Westside'), and
    the case or the signs of a name with one or two letters ('AA' and 'Aa', 'm/s' and 'ms').
    """
    return len({(spelling(v), _words(v)) for v in spellings}) == 1


def _words(value: str) -> str:
    """The words and numbers of a value, with the signs that can matter."""
    text = unicodedata.normalize("NFC", value)
    short = sum(map(str.isalpha, text)) < 3

    def between(run: re.Match) -> str:
        beside = run.string[: run.start()][-1:] + run.string[run.end() :][:1]
        return f" {run.group()} " if short or any(map(str.isdigit, beside)) else " "

    return " ".join(_BETWEEN.sub(between, text if short else text.casefold()).split())


LETTERS = 5  # in both. Shorter words are often one letter apart, such as 'low' and 'slow'
RARE = 0.005  # of the rows at most


def likely_typos(counts: pd.Series) -> dict:
    """{a rare value: the common one that it is one slip of the hand away from}.

    A slip is one letter too many, too few or wrong, or two that changed places. Only in a column
    where a few categories have nearly all rows: among names of people or places, two that differ
    by a letter are often two different ones.

    counts: how many rows each value has
    """
    rows = counts.sum()
    usual = counts[counts >= max(50, 0.01 * rows)]
    if len(usual) == len(counts) or usual.sum() < 0.95 * rows:
        return {}
    known = [(v, _plain(v), n) for v, n in usual.items()]
    found = {}
    for value, n in counts[counts <= RARE * rows].items():
        word = _plain(value)
        for right, other, many in known:
            if many >= 30 * n and _one_slip(word, other):
                found[value] = right
                break
    return found


def _plain(value: str) -> str:
    return " ".join(_BETWEEN.sub(" ", value).casefold().split())


def _one_slip(a: str, b: str) -> bool:
    """Whether one letter is wrong, missing or too many, or two neighbours changed places."""
    words = a.split(), b.split()
    if len(words[0]) == len(words[1]):  # 'plan a' and 'plan b' are two plans
        differ = [(x, y) for x, y in zip(*words) if x != y]
        if len(differ) != 1:
            return False
        ((a, b),) = differ
    if min(sum(map(str.isalpha, w)) for w in (a, b)) < LETTERS:
        return False
    if abs(len(a) - len(b)) > 1 or re.sub(r"\D", "", a) != re.sub(r"\D", "", b):
        return False
    start = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    x, y = a[start:], b[start:]
    swapped = len(x) == len(y) >= 2 and x[:2] == y[1::-1] and x[2:] == y[2:]
    return swapped or x[len(x) >= len(y) :] == y[len(y) >= len(x) :]
