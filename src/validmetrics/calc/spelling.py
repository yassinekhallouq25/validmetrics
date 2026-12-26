"""Whether two values are spellings of the same category."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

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
