"""Numbers, names and counts in sentences, and what a report calls the two datasets."""

from __future__ import annotations

import math
import re
from typing import Any, Optional, Sequence

# After a sentence about rows that are equal.
BY_CHANCE = "With so few different values, that can happen by chance."
# Below a table of spellings that differ in one of these.
MAY_DIFFER = (
    "What stands beside a digit, an accent, two words written as one, or the case of a short name "
    "can have a meaning, so there is no code that replaces those."
)


class Names:
    """What a report calls the two datasets.

    Checks write "the reference" and "the current data". When you named the datasets, such as
    "Train" and "Test", calling this with a text puts the names there.
    """

    _WORDS = re.compile(
        r"\b(?P<reference>[Tt]he reference\b|reference(?= rows?\b)|(?<=, )reference$)"
        r"|\b(?P<current>[Tt]he current data\b|current(?= (?:rows?|IDs?)\b))"
    )

    def __init__(self, current: Optional[str] = None, reference: Optional[str] = None):
        if current == reference:  # they would not tell the two apart
            current = reference = None
        self.given = {"current": current, "reference": reference}

    def of(self, side: str) -> str:
        """The name of one side, for a legend or a title."""
        return str(self.given[side] or side.capitalize())

    def __call__(self, text: str) -> str:
        if not any(self.given.values()):
            return text
        return self._WORDS.sub(lambda m: str(self.given[m.lastgroup] or m.group()), text)


def fmt_value(v: Any, fmt: str = "num") -> str:
    """A number as people read it. Formats: num, int, pct, score (always three decimals).

    A num can be a year, so it has no comma below 10,000. An int counts something.
    """
    if v is None or isinstance(v, float) and not math.isfinite(v):
        return "n/a"
    if isinstance(v, str):
        return v
    if fmt == "score":  # F1, AUC and the like, so that columns of them line up
        return f"{v:.3f}"
    if fmt == "pct":
        p = v * 100
        if round(p, 6) == round(p):
            return f"{round(p)}%"
        if 99.95 <= abs(p) < 100:  # one row of 10,000 is missing, so this is not all of them
            return f"{math.copysign(99.9, p)}%"
        return f"{p:.2g}%" if abs(p) < 1 else f"{p:.1f}%"
    if fmt == "int":
        return f"{int(v):,}"
    if (float(v).is_integer() or abs(v) >= 999.5) and abs(v) < 1e15:
        return _with_commas(v, 0)
    return f"{v:.3g}"


def fmt_own(v: Any) -> str:
    """A value of the data, so that people can look it up: 21.37, and not 21.4. One that takes many
    digits, such as an average, is shortened."""
    short = fmt_value(v)
    if isinstance(v, str) or not math.isfinite(v) or float(v).is_integer():
        return short
    for said in [*(_in_digits(v, digits) for digits in range(3, 7)), _with_commas(v, 2)]:
        if math.isclose(float(said.replace(",", "")), v, rel_tol=1e-7):
            return said
    return short


def _with_commas(v: float, places: int) -> str:
    """1977.5 and 12,345.6."""
    return f"{v:.{places}f}" if abs(v) < 9999.5 else f"{v:,.{places}f}"


def in_points(difference: float) -> str:
    """How far apart two shares are, such as '12.5 percentage points'. With 12.5%, nobody knows of
    what."""
    n = fmt_value(abs(difference), "pct").rstrip("%")
    return f"{n} percentage point{'' if n == '1' else 's'}"


def fmt_ends(ends: Sequence[float], spread: float = math.inf) -> list:
    """The ends of ranges as people read them. Within one city, all latitudes are 48.9 in three
    digits, so there are more of them when it takes that to tell two ends apart.

    spread: how far apart the values of the column are. No end is off by more than 2% of it
    """
    digits, said = 3, [fmt_value(v) for v in ends]
    while digits < 17:
        off = max((abs(float(t.replace(",", "")) - v) for t, v in zip(said, ends)), default=0)
        if len({*said}) == len({*ends}) and off <= spread / 50:
            break
        digits += 1
        said = [_in_digits(v, digits) for v in ends]
    return said


def _in_digits(v: float, digits: int) -> str:
    if abs(v) < 1:
        return f"{v:.{digits}g}"
    return _with_commas(v, max(0, digits - len(str(int(abs(v))))))


def plural(n: int, word: str, many: str = "") -> str:
    """'1 row', '3 rows'."""
    return f"{n:,} {word if n == 1 else many or word + 's'}"


def lasting(seconds: float) -> str:
    """'1 hour 29 minutes': a length of time in no more than three units."""
    if seconds < 60:
        return f"{seconds:.3g} second" + ("" if seconds == 1 else "s")
    left, parts = round(seconds), []
    for word, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        n, left = divmod(left, size)
        parts.append((n, word))
    first = next(i for i, (n, _) in enumerate(parts) if n)
    return " ".join(plural(n, word) for n, word in parts[first : first + 3] if n)


def says(n: int, word: str, verb: str, many: str = "") -> str:
    """'1 row repeats', '3 rows repeat'. ``verb`` is the plural form."""
    one = {"have": "has", "mix": "mixes"}.get(verb, verb + "s")
    return f"{plural(n, word, many)} {one if n == 1 else verb}"


def says_or_may(n: int, unsure: int, word: str, verb: str, rest: str, many: str = "") -> str:
    """'2 columns hide gaps. 1 more column may do so.' For a finding with some that are not sure."""
    if not n:
        return f"{plural(unsure, word, many)} may {verb} {rest}."
    others = plural(unsure, f"more {word}", many and f"more {many}")
    return f"{says(n, word, verb, many)} {rest}." + (f" {others} may do so." if unsure else "")


def rows_of(counts: dict) -> str:
    """'25 rows of churn', for the rarest of several classes. ``counts`` is {class: rows}."""
    name = min(counts, key=counts.get)
    return f"{plural(counts[name], 'row') if counts[name] else 'no row'} of {name}"


def unnoticed(basis: str, what: str, less: str = "A smaller change") -> str:
    """Why a pass says little. ``basis`` is what it rests on, such as '25 rows of churn'."""
    start = f"With {basis or 'so few rows'}, only {what} would stand out from chance."
    return f"{start} {less} can go unnoticed."


def not_counted(n: int, lacks: str, of: str = "", where: str = "") -> str:
    """A sentence about rows that a check had to leave out: '3 rows have no ID and don't count.'
    Empty when there are none.

    of, where: what they don't count for, and where they are: ' for F1' and 'On the reference, '
    """
    if not n:
        return ""
    lost = f"{says(n, 'row', 'have')} no {lacks} and {'does' if n == 1 else 'do'}n't count"
    return f"{where}{lost}{of}."


def capital(text: str) -> str:
    """The same text, to start a sentence with."""
    return text[:1].upper() + text[1:]


def small(text: str) -> str:
    """The same text, to go on in a sentence. Abbreviations such as F1 stay as they are."""
    return text[:1].lower() + text[1:] if re.match(r"\w[a-z ]", text) else text


def some(names: Sequence, most: int = 5) -> str:
    """'a and b', or 'a, b, c and 4 more'."""
    names = [str(name) for name in names]
    if len(names) > most:
        return f"{', '.join(names[:most])} and {len(names) - most:,} more"
    return "".join(listed(names))


def listed(items: list) -> list:
    """The items with commas and an 'and' between them, for a sentence made of parts."""
    out: list = []
    for i, item in enumerate(items):
        out += [" and " if i == len(items) - 1 else ", "] if i else []
        out.append(item)
    return out


def numbered(names: Sequence[str]) -> list:
    """The same names, with a number behind those that come again: 'A', 'A (2)'. No two are equal,
    also when one of the names looks like that already."""
    out: dict = {}  # in order, and quick to look in
    given = {*names}
    for name in names:
        one, k = name, 1
        while one in out or k > 1 and one in given:
            k += 1
            one = f"{name} ({k})"
        out[one] = True
    return [*out]


def clip(text: str, limit: int = 110) -> str:
    """A text on one line, cut when it is long."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
