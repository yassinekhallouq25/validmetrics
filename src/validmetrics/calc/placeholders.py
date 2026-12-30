"""The words, signs and codes that people and programs write where there is no value.

Some stand for a gap in every column, such as 'N/A'. Others have a meaning in some: 'none' beside
'mild' and 'severe', '-' beside '+', or 999 among prices.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

_GAPS = {"", "?", "\x00", "n/a", "#n/a", "nan", "<na>", "null", "(null)"}
_WORDS = {"none", "na", "nil", "missing", "not applicable", "not available", "undefined"}
_SIGNS = {"-", "--", "."}
# In a column of numbers. 'none', 'nil' and '-' are not among them, because some write them for 0.
_NO_NUMBER = _GAPS | (_WORDS - {"none", "nil"}) | {"unknown", "."}
_CODES = [
    *(-1.0, -9.0, -99.0, -999.0, -9999.0, -99999.0),
    *(99.0, 999.0, 9999.0, 99999.0, 999999.0),
]


def _plain(s: pd.Series) -> pd.Series:
    return s.str.strip().str.casefold()


def can_be_a_gap(s: pd.Series, own: frozenset = frozenset()) -> pd.Series:
    """True for strings such as 'N/A', 'none' and '-', and for your own words in lower case."""
    words = _plain(s)
    hit, signs = words.isin(_GAPS | _WORDS | own), words.isin(_SIGNS)
    return hit | signs if signs.any() and not named_by_signs(s) else hit


def is_a_gap(s: pd.Series, own: frozenset = frozenset()) -> pd.Series:
    """True only for those that never mean anything else, such as 'N/A', and for your own words."""
    return _plain(s).isin(_GAPS | own)


def can_be_a_name(s: pd.Series) -> pd.Series:
    """True for words that are a gap in one column and a category in another, such as 'none'."""
    return _plain(s).isin(_WORDS)


def says_no_number(s: pd.Series) -> pd.Series:
    """True for what can only mean that the number of this row is not known, such as 'unknown'."""
    return _plain(s).isin(_NO_NUMBER)


def only_signs(s: pd.Series) -> pd.Series:
    """True for strings without a letter or a digit, such as '###' and '+'."""
    return ~s.str.contains(r"[^\W_]", regex=True)


def only_punctuation(s: pd.Series) -> pd.Series:
    """True for strings that say nothing, such as '###' and '...'. An emoji does say something, and
    so do '+', '$' and '♀'."""
    out = only_signs(s).to_numpy(dtype=bool, copy=True)
    out[out] = [all(unicodedata.category(ch)[0] != "S" for ch in value) for value in s[out]]
    return pd.Series(out, index=s.index)


def named_by_signs(s: pd.Series) -> bool:
    """Whether the categories in a column are called '+' and '-', or '$' and '$$'. Of two, a single
    one is enough, as in '-' and 'positive'."""
    names = pd.Series(s.unique(), dtype=object)
    names = names[~is_a_gap(names)]
    enough = 1 if len(names) == 2 else len(names) // 2 + 1
    return len(names) > 1 and only_signs(names).sum() >= enough


def codes(v: np.ndarray) -> dict:
    """{a number that can stand for a gap, such as -999: whether it can be nothing else}.

    It counts only when repeated and far from the rest of the column. It is sure when it is below 0
    and nothing else is, or nothing else comes near. But -1 can come right after 0, and 999 can be a
    price, as can 9. Where that is in the column as well, -9 can be money that went back.
    """
    rest = v[~np.isin(v, _CODES)]
    if len(rest) < 20:
        return {}
    q1, q3 = np.quantile(rest, [0.25, 0.75])
    reach = 3 * (q3 - q1) or 1.0
    low, high = min(rest.min(), q1 - reach), max(rest.max(), q3 + reach)
    found = {}
    for code in _CODES:
        odd = bool(code < 0 <= rest.min())
        if (odd or code < low or code > high) and (v == code).sum() >= 3:
            alone = odd or abs(code) >= 10 * np.abs(rest).max()
            found[code] = code < -1 and -code not in v and bool(alone)
    if _cut_off_zero(rest):
        found[0.0] = False
    return found


def _cut_off_zero(v: np.ndarray) -> bool:
    """Whether 0 lies far below all other values, such as a blood pressure of 0. In a column of
    counts or amounts, others come close to it. When many rows have it, it says "none"."""
    others = v[v != 0]
    share = 1 - len(others) / len(v)
    if not 0 < share <= 0.2 or len(v) < 100 or others.min() < 0 or len(np.unique(others)) < 20:
        return False
    q1, mid, q3 = np.quantile(others, [0.25, 0.5, 0.75])
    return bool(others.min() > max(0.25 * mid, q3 - q1))
