"""Text that an encoding or an export has damaged."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Optional

import pandas as pd

_HTML = re.compile(
    r"&(?:amp|lt|gt|quot|nbsp|apos|#\d{2,5}|#x[0-9a-f]{2,5});"
    r"|</?(?:br|p|div|span|a|b|i|li|ul|td|tr|table|font|img)\b[^>]*>",
    re.I,
)
_ESCAPE = re.compile(r"\\u[0-9a-f]{4}|\\x[0-9a-f]{2}|\\[nrt](?![a-z])", re.I)
# What a spreadsheet makes of 123456789012, and of a formula that failed.
_CUT_SHORT = re.compile(r"^\s*\d[.,]\d+E\+\d{2,3}\s*$")
_FORMULA = re.compile(
    r"^\s*#(?:REF!|NAME\?|VALUE!|DIV/0!|NUM!|NULL!|SPILL!|CALC!|ZAHL!|NOM\s?\?|VALEUR\s?!)"
)
_USUAL_SYMBOLS = {*".,;:!?'\"()-/%&+*=@#$_[]{}<>|~^`\\", *"’‘“”–—…«»€£°"}


def mended(text: str) -> str:
    """The text without half characters. Python can keep one, but no file can, so a sign that says
    "unknown character" takes its place."""
    if text.isascii():
        return text
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _garbled(word: str) -> bool:
    """True for UTF-8 text that was read with a Western encoding, such as 'cafÃ©' for 'café'."""
    if word.isascii():
        return False
    for code in ("cp1252", "latin-1"):
        try:
            return word.encode(code).decode("utf-8") != word
        except UnicodeError:
            continue
    return False


def _wrong_encoding(t: str) -> Optional[str]:
    return None if t.isascii() else next((w for w in t.split() if _garbled(w)), None)


def _lost_character(t: str) -> Optional[str]:
    return "\ufffd" if "\ufffd" in t else None


def _control_character(t: str) -> Optional[str]:
    odd = (ch for ch in t if unicodedata.category(ch) in ("Cc", "Co", "Cn"))
    return next((ch for ch in odd if ch not in "\t\n\r"), None)


def _first(pattern: re.Pattern):
    def find(t: str) -> Optional[str]:
        hit = pattern.search(t)
        return hit.group() if hit else None

    return find


# Each test returns the damaged piece of a text, or None.
_DAMAGE = {
    "Wrong encoding": _wrong_encoding,
    "Lost characters": _lost_character,
    "Control characters": _control_character,
    "Long number cut short": _first(_CUT_SHORT),
    "Formula error": _first(_FORMULA),
    "HTML left in": _first(_HTML),
    "Escape codes left in": _first(_ESCAPE),
}


def _around(text: str, piece: str, room: int = 14) -> str:
    """The damaged piece with a little of the text before and after it."""
    at = text.index(piece)
    a, b = max(0, at - room), min(len(text), at + len(piece) + room)
    return ("..." if a else "") + text[a:b] + ("..." if b < len(text) else "")


def find_damage(t: pd.Series) -> tuple:
    """[(problem, share of values, examples)], and which values have any problem."""
    value = t.drop_duplicates()
    found = {name: [test(v) for v in value] for name, test in _DAMAGE.items()}
    found = pd.DataFrame(found, index=value.to_numpy(), dtype=object)
    hit = found.notna()
    every = hit.loc[t.to_numpy()]
    out = []
    for name in _DAMAGE:
        if hit[name].any():
            worst = hit.index[hit[name]][:3]
            examples = [_around(v, found[name][v]) for v in worst]
            out.append((name, float(every[name].mean()), examples))
    return out, every.any(axis=1).to_numpy()


def unusual_symbols(t: pd.Series) -> list:
    """[(symbol, its name, share of values that have it)]"""
    marks = Counter(
        ch
        for v in t
        for ch in dict.fromkeys(v)  # each once, in the order of the text
        if not ch.isalnum() and not ch.isspace() and ch not in _USUAL_SYMBOLS
    )
    return [
        (ch, unicodedata.name(ch, "unnamed").capitalize(), n / len(t))
        for ch, n in marks.most_common(8)
    ]
