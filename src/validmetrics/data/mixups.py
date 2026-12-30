"""Inputs that can't be right, such as percentages where probabilities should be.

Left alone, they would make every score wrong or perfect without a word. What is wrong for sure
raises a ValueError here that says what to do. A doubt becomes a sentence for the reader.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np
import pandas as pd
from pandas.api import types as pt

from ..calc.values import (
    EXACT,
    amounts_with_signs,
    as_str,
    float_type,
    has_decimals,
    in_order,
    infinities,
    is_number,
    name_of,
    strings,
)
from ..snippets import source
from ..wording import capital, clip, plural, some

NOISE = 5.5e-6  # so far is the sum of a thousand numbers with 32 bits from 1
STORED = 1e-7  # and so far is one of them from the decimal number that it stands for
FEW = 20  # rows. With fewer, a poor model explains what looks like a mix-up
_SIDES = ("current", "reference")
_HELD_OUT = ("test", "valid")  # how the name of such a dataset starts


def reject_values(**roles):
    """Each role takes the name of a column. It is easy to pass what is in it instead."""
    many = (np.ndarray, pd.Series, pd.DataFrame, pd.Index, list, set, dict)
    for role, v in roles.items():
        wrong = isinstance(v, many)
        if role == "proba":  # one column for each class is fine
            wrong = isinstance(v, (np.ndarray, pd.Series)) and v.dtype.kind in "fiub"
        if wrong:
            raise TypeError(
                f"{role} takes the name of a column (got: {type(v).__name__}). If these are the "
                f"values, put them into the table first: df[{source(role)}] = ..."
            )


def reject_two_roles(roles: Sequence, features: Sequence):
    """A model that is compared with itself, or that is given the answer, looks perfect.

    roles: (role, column) for each column that is no feature
    """
    taken: dict = {}
    for role, c in roles:
        if role == "the index" and taken.get(c) == "the datetime":  # rows named by their time
            continue
        if c in taken:
            hint = ""
            if {taken[c], role} == {"the prediction", "a probability"}:
                hint = ". Leave out prediction= when you only have probabilities"
            raise ValueError(f"{c!r} can't be both {taken[c]} and {role}{hint}")
        taken[c] = role
    for c in features:
        if taken.get(c) in ("the label", "the prediction", "a probability"):
            raise ValueError(f"{c!r} is {taken[c]}, so it can't be a feature too")
    twice = [c for c in dict.fromkeys(features) if features.count(c) > 1]
    if twice:
        raise ValueError(f"features has columns more than once: {twice}")


def reject_one_name_twice(columns: Sequence):
    """A report calls a column by its name as a text. There, 1 and "1" would be the same one."""
    known: dict = {}
    for c in dict.fromkeys(columns):
        other = known.setdefault(str(c), c)
        if other != c:
            raise ValueError(
                f"The names {source(other)} and {source(c)} read the same in a report. Give one of "
                "the two columns another name"
            )


def reject_two_tasks(sides: dict):
    """The same column can't hold classes in one dataset and amounts in the other.

    sides: {"current": Dataset}, and "reference" when there is one
    """
    said = [(_called(side, ds), ds.task) for side, ds in sides.items() if ds.task]
    if len({task for _, task in said}) > 1:
        both = " and ".join(f"{name} has task={source(task)}" for name, task in said)
        raise ValueError(f"Both datasets need the same task, but {both}.")


def _called(side: str, ds) -> str:
    return ds.name or f"the {side} dataset"


def reject_words(columns: Sequence):
    """Names such as 'high' where amounts should be. A few of them only count as gaps."""
    reject_signs(columns)
    for values in columns:
        words = _words(values)
        if len(words) and 2 * len(words) >= len(values):
            what = "The prediction" if values.name is None else repr(values.name)
            raise ValueError(
                f"{what} holds words such as {source(words.iloc[0])}, and a regression needs "
                "numbers."
            )


def reject_signs(columns: Sequence):
    """Texts such as '$1,234.50' where amounts should be."""
    for values in columns:
        if one := _with_signs(values):
            what = "The prediction" if values.name is None else repr(values.name)
            raise ValueError(
                f"{what} holds amounts as text, such as {source(one)}. Make numbers of them first. "
                "vm.MixedTypes().run(df).fix has code for that, when nothing would get lost."
            )


def _with_signs(values: pd.Series) -> str:
    """One of the amounts with signs such as $ or %, when at least half of the values are some."""
    words = _words(values)
    if not len(words):
        return ""
    some = words[amounts_with_signs(words).to_numpy(dtype=bool)]
    return str(some.iloc[0]) if len(some) and 2 * len(some) >= len(values) else ""


def _words(values: pd.Series) -> pd.Series:
    """What can't be read as a number."""
    if is_number(values):
        return values.iloc[:0]
    return values[pd.to_numeric(strings(values), errors="coerce").isna().to_numpy()]


def reject_decimals(labels: Sequence, predictions: Sequence, stored: bool):
    """Predictions such as 0.73 for a label with classes.

    stored: whether they come from a column and not from a model
    """
    odd = [p for p in predictions if has_decimals(p)]
    if not odd or any(map(has_decimals, labels)):
        return
    said = pd.concat(odd).astype(float)
    some, hint = next(v for v in said if v % 1), ""
    if said.between(0, 1).all():
        how = "pass it as proba=" if stored else "give it a predict_proba method"
        hint = f" If it is a probability, {how} instead."
    raise ValueError(
        f"The label has classes such as {source(labels[0].iloc[0])}, but the prediction has "
        f'numbers such as {some:.6g}.{hint} If both are amounts, say task="regression".'
    )


def reject_other_names(known: set, said: set, rows: int):
    """Predictions such as 'yes' for a label with 0 and 1.

    known: the classes in the label
    said:  the classes that are predicted
    rows:  how many have a label
    """
    if known & said or not said or len(known) < 2 or rows < FEW:
        return
    raise ValueError(
        f"None of the classes in the label is ever predicted: the label has {_some(known)}, and "
        f"the prediction has {_some(said)}. Write them the same way in both."
    )


def _some(names: set) -> str:
    first = ", ".join(clip(name, 30) for name in in_order(names)[:3])
    return first + (" and others" if len(names) > 3 else "")


def about_swapped_sides(sides: dict) -> list:
    """What to say when the names of two datasets suggest that they changed places."""
    current, reference = (str(ds and ds.name or "") for ds in map(sides.get, _SIDES))
    if not (current.lower().startswith("train") and reference.lower().startswith(_HELD_OUT)):
        return []
    return [
        f"{current} is judged against {reference}. For a train/test split you probably want the "
        "other way round: run(test, train)."
    ]


def about_forgotten_roles(sides: dict, model) -> list:
    """What to say when one dataset knows what a column is for, and the other one has the column
    too, but wasn't told. There it would be a feature, and most checks would have nothing to do."""
    if len(sides) < 2:
        return []
    found, both = [], [("reference", "current"), ("current", "reference")]
    for one, other in both:
        theirs = {c for _, c in sides[other]._roles()}
        roles = [(role, c) for role, c in sides[one]._roles() if c in sides[other].df]
        roles = [(role, c) for role, c in roles if c not in theirs]
        if roles:
            said = some([f"{c!r} is {role}" for role, c in roles])
            found.append(
                f"In the {one} data {said}, but the {other} data doesn't say so. Add "
                f"{_as_arguments(sides[one], [c for _, c in roles])} to its vm.Dataset(...)."
            )
    answered = {k: ds.prediction is not None or bool(ds.proba) for k, ds in sides.items()}
    if answered["reference"] and not answered["current"] and model is None and not found:
        found.append(
            "The reference data has predictions and the current data has none, so nothing is said "
            "about how the model does now. Pass model=..., or a table with its predictions."
        )
    return found


def _as_arguments(ds, columns: Sequence) -> str:
    """The roles of these columns, the way they are written in ``vm.Dataset``."""
    roles = [(r, getattr(ds, r)) for r in ("label", "prediction", "proba", "datetime", "index")]
    held = [(r, v, ds.proba_columns if r == "proba" else [v]) for r, v in roles]
    return ", ".join(f"{r}={source(v)}" for r, v, cs in held if any(c in columns for c in cs))


def about_row_numbers(sides: dict) -> list:
    """What to say when a feature only counts the rows, such as the index that pandas writes into
    a CSV file. In two parts of one table it differs, and everything looks as if it had drifted."""
    every = ((ds.df[c], c) for ds in sides.values() for c in ds.features)
    found = dict.fromkeys(c for s, c in every if len(s) >= 50 and counts_rows(s, c))
    return [
        f"{c!r} only counts the rows, and it is among the features. Leave it out: "
        f"df.drop(columns={source(c)}), or name it as the ID: vm.Dataset(..., index={source(c)})."
        for c in found
    ]


def counts_rows(s: pd.Series, name) -> bool:
    """Whether a column holds the numbers of the rows. When pandas made up its name, they can be in
    any order."""
    if not pt.is_integer_dtype(s) or s.isna().any():
        return False
    if str(name).startswith("Unnamed: "):
        return bool(s.is_unique)
    v = s.to_numpy(dtype=float)
    return bool(v[0] in (0, 1) and (np.diff(v) == 1).all())


def about_one_class_twice(values: pd.Series) -> str:
    """What to say when a label has two values with the same name, such as 1 and '1'."""
    try:
        every = values.unique()
    except TypeError:  # lists, as with several labels per row
        return ""
    names = pd.Series(as_str(every), dtype=object)
    again = names[names.duplicated(keep=False)]
    if again.empty:
        return ""
    one, other = (source(every[i]) for i in again.index[again == again.iloc[0]][:2])
    return (
        f"{values.name!r} holds both {one} and {other}, which count as the same class. If they are "
        "not, give one of them another name."
    )


def about_two_ways_to_write(one: pd.Series, other: pd.Series) -> str:
    """What to say when one column has 1 where the other has '1'."""
    ours, theirs = ({name_of(v): v for v in s.unique()} for s in (one, other))
    for name in in_order(ours.keys() & theirs.keys()):
        if isinstance(ours[name], str) != isinstance(theirs[name], str):
            a, b = source(ours[name]), source(theirs[name])
            return f"{one.name!r} holds {a} and {other.name!r} {b}, which count as the same class."
    return ""


def about_numbers_as_text(labels: pd.Series) -> str:
    """What to say when most values of a label with many classes are numbers, stored as text."""
    words, classes = _words(labels), len({*as_str(labels.unique())})
    if one := _with_signs(labels):
        return (
            f"{labels.name!r} holds amounts as text, such as {source(one)}, which are taken as "
            f"{classes:,} classes. Make numbers of them first."
        )
    if 2 * len(words) >= len(labels):
        return ""
    such = f" and words such as {source(words.iloc[0])}" if len(words) else ""
    return (
        f"{labels.name!r} holds numbers as text{such}, which are taken as {classes:,} classes. If "
        'they are amounts, say task="regression". With task="classification", this note goes away.'
    )


def about_long_amounts(labels: pd.Series) -> str:
    """What to say when whole numbers are so long and so far apart that no score can be exact."""
    v = pd.to_numeric(labels, errors="coerce")
    if v.dtype.kind in "iu":
        lost = max(abs(int(v.min())), abs(int(v.max()))) >= EXACT
        lost &= int(v.max()) - int(v.min()) >= EXACT
    else:  # those that are too large for any type are Python objects
        lost = labels.dtype == object and pt.infer_dtype(labels, skipna=True) == "integer"
        lost = lost and max(map(abs, labels.dropna())) >= EXACT
    if not lost:
        return ""
    return (
        f"{labels.name!r} holds whole numbers beyond 2**53 that are too far apart, or too large, "
        "to score exactly. Errors in their last digits can count as none."
    )


def about_odd_amounts(sides: dict) -> list:
    """What to say when some labels are no amounts, such as 'unknown' or infinity.

    sides: as in ``reject_two_tasks``
    """
    said = []
    for side, ds in sides.items():
        if ds.label is None:
            continue
        labels = ds.df[ds.label].dropna()
        words, endless = _words(labels), sum(infinities(labels).values())
        odd = []
        if endless:
            odd.append(plural(endless, "infinite label"))
        if len(words):
            kind = "that is no number" if len(words) == 1 else "that are no numbers"
            odd.append(f"{plural(len(words), 'label')} {kind} ({source(words.iloc[0])})")
        if odd:
            them = "it" if endless + len(words) == 1 else "them"
            has = f"{_called(side, ds)} has {' and '.join(odd)}"
            said.append(f"{capital(has)}. No score counts {them}.")
    return said


class Given(NamedTuple):
    """Probabilities as they came."""

    p: np.ndarray  # exactly these numbers with 64 bits, and nan for any kind of gap
    stored: tuple  # the type of each column: a float with 16, 32 or 64 bits

    @classmethod
    def of(cls, values: Any) -> Given:
        """values: a table or an array, with one column per class or a single one"""
        table = values if isinstance(values, pd.DataFrame) else None
        found = np.asarray(values)
        # numpy can't read the gap of pandas.
        p = np.where(pd.isna(found), np.nan, found).astype(float, copy=False)
        if table is not None:  # each column has a type of its own
            types = [float_type(table.iloc[:, k]) for k in range(table.shape[1])]
        else:
            own = float_type(values) if isinstance(values, pd.Series) else found.dtype
            types = [own] * (p.shape[1] if p.ndim > 1 else 1)
        short = (np.dtype("float16"), np.dtype("float32"))
        return cls(p, tuple(t if t in short else np.dtype(float) for t in types))

    def pick(self, places: list) -> Given:
        return Given(self.p[:, places], tuple(self.stored[k] for k in places))

    def with_rest(self) -> Given:
        """That of one class, and before it what it leaves over for the other of two."""
        p = as_decimals(self.p.ravel(), self.stored[0])
        return Given(np.column_stack([left_over(p), p]), (np.dtype(float),) * 2)

    def columns(self) -> list:
        """Each column in the type that it had."""
        return [v.astype(t) for v, t in zip(self.p.T, self.stored)]


def as_probabilities(given: Given, name: str) -> Given:
    """The same numbers, when they can be probabilities. A gap in a row stays a gap.

    They have to lie between 0 and 1. With one column per class, each row has to add up to 1, apart
    from what rounding explains (see ``corrected``). ``name`` starts the message otherwise.
    """
    p = given.p
    if not len(p) or np.isnan(p).all():
        return given
    low, high = float(np.nanmin(p)), float(np.nanmax(p))
    if low < -1e-6 or high > 1 + 1e-6:
        hint = "Raw scores, such as log-odds, have to be turned into probabilities first."
        if low >= 0 and 10 < high <= 100.0001:
            hint = "If they are percentages, divide them by 100."
        raise ValueError(
            f"{name}: values go from {low:.3g} to {high:.3g}, and a probability lies between 0 and "
            f"1. {hint}"
        )
    p = np.clip(p.astype(float), 0, 1)
    off = ~_adds_up(p) & ~np.isnan(p).any(axis=1)
    if p.shape[1] > 1 and off.any():
        off &= ~_room(*_as_meant(p, given.stored), p, given.stored)[2]
        if off.any():
            raise ValueError(
                f"{name}: {off.sum():,} of {len(p):,} rows don't add up to 1, such as one with "
                f"{p[off][0].sum():.6g}. Give one column for every class, or divide each row by "
                "its sum."
            )
    return Given(p, given.stored)


def corrected(given: Given) -> tuple:
    """(probabilities that add up to 1, True for each row that didn't as it came). All scores rest
    on the same ones, and what is told about them comes from here as well.

    Each number moves by the same share of what rounding could have done to it, and by no more. So
    0.3 stays between 0.25 and 0.35, and the order in a row stays too. That starts from the numbers
    that were meant (see ``_as_meant``), so the types of the columns make no class the likelier one.
    A row that is off by the noise of its numbers stays as it is. One with a gap has none.

    With two classes, one of them is what the other leaves over. That of the positive class counts
    as it came, because a threshold is about that. That of the other only steps in for a gap. Both
    are decimal numbers then (see ``as_decimals``), like the threshold that they are compared with.
    """
    p = given.p
    if p.shape[1] == 2:
        no, yes = (as_decimals(v, t) for v, t in zip(p.T, given.stored))
        off = ~(_adds_up(p) | _adds_up(np.column_stack([no, yes])))  # also with a gap
        yes = np.where(np.isnan(yes), left_over(no), yes)
        return np.column_stack([1 - yes, yes]), off & ~np.isnan(yes)
    p = np.where(np.isnan(p).any(axis=1, keepdims=True), np.nan, p)
    meant, twin = _as_meant(p, given.stored)
    lack = 1 - meant.sum(axis=1)
    off = ~_adds_up(meant) & ~np.isnan(lack)
    if off.any():
        down, up, _ = _room(meant[off], twin[off], p[off], given.stored)
        room = np.where(lack[off, None] > 0, up, down)
        meant[off] += (lack[off] / room.sum(axis=1))[:, None] * room
    return meant, off & ~_adds_up(p)


def _adds_up(p: np.ndarray) -> np.ndarray:
    """True for each row that adds up to 1, apart from the noise of its numbers. The last bits of a
    sum depend on the order of the columns, so they don't count."""
    return np.abs(p.sum(axis=1) - 1).round(12) <= NOISE


def _as_meant(p: np.ndarray, stored: tuple) -> tuple:
    """(the numbers that the columns stand for, whatever the type of each; True for each one that
    comes from a more exact one beside it). Both are new arrays.

    Beside a 0.3 with 64 bits, one with 16 is 0.30004883, and would make its class the most likely
    one. So both are read as the decimal number. A longer one such as 1/3 or 3/7 becomes another
    decimal in each type. So in a row with more decimals than a type can hold, or with decimals that
    don't add up, a number counts as the same as a more exact one beside it, if that would have been
    stored like it. If several different ones would, nothing tells which it is, and it stays as it
    is read. When all have 32 or all have 64 bits, equal numbers are equal.
    """
    twin = np.zeros(p.shape, dtype=bool)
    if len({*stored}) == 1 and stored[0].itemsize > 2:
        return p.copy(), twin
    meant = np.column_stack([as_decimals(v, t) for v, t in zip(p.T, stored)])
    off = np.abs(meant.sum(axis=1) - 1) > 1e-12
    longer = {
        size: off | (np.abs(meant - meant.round(places)) > 1e-12).any(axis=1)
        for size, places in ((2, 4), (4, 6))
    }
    sizes = np.array([t.itemsize for t in stored])
    for own in (np.dtype("float32"), np.dtype("float16")):  # 16 bits need to know what 32 stand for
        exact = meant[:, sizes > own.itemsize]
        for k in np.flatnonzero(sizes == own.itemsize) if exact.size else ():
            fits = p[:, sizes > own.itemsize].astype(own) == p[:, [k]]
            low, high = np.where(fits, exact, 2).min(axis=1), np.where(fits, exact, -1).max(axis=1)
            one = longer[own.itemsize] & fits.any(axis=1) & (high - low < 1e-12)
            meant[one, k], twin[one, k] = high[one], True
    # Long numbers with 16 bits can add up only as they are stored. Beside a twin, that is chance,
    # as long as they have the room to add up without it.
    room = _by_half_floats(p * [t.itemsize == 2 for t in stored])[0].sum(axis=1)
    chance = twin.any(axis=1) & (np.abs(p.sum(axis=1) - 1) <= room)
    kept = _adds_up(p) & ~_adds_up(meant) & ~chance
    return np.where(kept[:, None], p, meant), twin & ~kept[:, None]


def as_threshold(v: Any) -> Any:
    """The decimal number that a threshold stands for, like those that are compared with it."""
    short = isinstance(v, (np.float16, np.float32))
    return float(as_decimals(np.array([v], dtype=float), v.dtype)[0]) if short else v


def as_decimals(p: np.ndarray, stored: np.dtype) -> np.ndarray:
    """The decimal numbers that a column stands for: 0.7 for what is 0.699999988 with 32 bits.

    Each number gets the shortest one that is stored in the same way, as NumPy and pandas print it.
    So a larger number stays the larger one, and each depends on nothing but itself. A column with
    64 bits stays as it is.

    p: the exact numbers, with 64 bits
    """
    if stored.itemsize >= 8:
        return p
    values, places = np.unique(p.astype(stored), return_inverse=True)
    parts = np.array_split(values, len(values) // 100_000 + 1)  # as text, they take much memory
    return np.concatenate([v.astype(str).astype(float) for v in parts])[places]


def left_over(p: np.ndarray) -> np.ndarray:
    """What these probabilities leave over for the other of two classes, in decimals: 0.8 leaves
    0.2, and not 0.19999999999999996. So 1 leaves nothing, and any number below it leaves something.
    """
    rest = 1 - p
    # Close to 1, a number can have a 16th decimal. It counts if it leads back to the same number.
    # What has fewer belongs to a neighbour, so two different numbers never leave the same.
    last = rest.round(16)
    own = (p >= 0.5) & (1 - last == p) & (last.round(15) != last)
    rest = np.where(own, last, rest)
    return np.where(p.round(15) == p, (1 - p).round(15), rest)


def most_likely(p: np.ndarray) -> np.ndarray:
    """True for the class with the highest probability in each row, and for all that share it."""
    return p >= p.max(axis=1, keepdims=True) - 1e-12


def tells_no_class(p: np.ndarray) -> np.ndarray:
    """True for each row with the same probability for all of three or more classes. To take the
    first one would make up an answer, such as for a row that was rounded to nothing but 0."""
    if p.shape[1] < 3:
        return np.zeros(len(p), dtype=bool)
    return p.max(axis=1) - p.min(axis=1) < 1e-12


def _room(p: np.ndarray, twin: np.ndarray, came: np.ndarray, stored: tuple) -> tuple:
    """(how much lower and how much higher each number can have been before it was rounded, and True
    for each row that can have added up to 1 then). One that adds up as it is needs no room.

    p, twin: the numbers that were meant, as ``_as_meant`` returns them
    came:    the numbers as they were stored
    stored:  the type of each column
    """
    half_floats = np.array([t.itemsize == 2 for t in stored]) & np.ones(p.shape, dtype=bool)
    down, up, fine = np.zeros(p.shape), np.zeros(p.shape), _adds_up(p)
    lack = 1 - p.sum(axis=1)
    # A number with a more exact twin only moves when the others don't explain it.
    for way, which in (
        (_by_decimals, None),
        (_by_digits, None),
        (_by_half_floats, half_floats & ~twin),
        (_by_half_floats, half_floats),
    ):
        rest = np.flatnonzero(~fine)
        if not len(rest):
            break
        if which is None:
            lower, higher = way(p[rest])
        else:  # this room is around the number as it was stored
            lower, higher = way(came[rest] * which[rest])
            beside = (p[rest] - came[rest]) * which[rest]
            lower, higher = lower + beside, higher - beside
        lower, higher = np.minimum(lower, p[rest]), np.minimum(higher, 1 - p[rest])
        fits = ((-lack[rest] - lower.sum(axis=1)).round(12) <= STORED) & (
            (lack[rest] - higher.sum(axis=1)).round(12) <= STORED
        )
        down[rest[fits]], up[rest[fits]] = lower[fits], higher[fits]
        fine[rest[fits]] = True
    empty = lack == 1
    if empty.any():  # a row of zeros doesn't tell how it was rounded, and the complete others do
        others, _ = _by_decimals(p[~empty & ~np.isnan(lack)])
        fine[empty] = len(others) > 0 and others.min() * p.shape[1] >= 1 - STORED
    return down, up, fine


def _by_decimals(p: np.ndarray) -> tuple:
    """How much (lower, higher) each number can have been before it was rounded to a number of
    decimals. 0 where a row has more than six. Rows can come from places that round differently."""
    half = np.zeros(p.shape)
    for places in (6, 5, 4, 3, 2, 1):
        half[(np.abs(p - p.round(places)) <= STORED).all(axis=1)] = 0.5 / 10**places
    return half, half


def _by_digits(p: np.ndarray) -> tuple:
    """The same for three to six significant digits: 0.333 and 0.0123 both have three."""
    # Just below 0.1, the last of three digits is worth less than just above it.
    below, above = (
        np.floor(np.log10(np.maximum(p, 1e-300) * (1 + sign * STORED))) for sign in (-1, 1)
    )
    digits = np.zeros((len(p), 1))
    for n in (6, 5, 4, 3):
        step = 10.0 ** (above - n + 1)
        same = np.abs(p - np.round(p / step) * step) <= STORED * p
        digits[same.all(axis=1)] = n
    known = (digits > 0) & (p > 0)
    return tuple(np.where(known, 0.5 * 10.0 ** (size - digits + 1), 0) for size in (below, above))


def _by_half_floats(p: np.ndarray) -> tuple:
    """The same for numbers with 16 bits, which have a little more than three digits. Half of it is
    how they are stored, and half is that the model divided such numbers."""
    return p * 2.0**-10, p * 2.0**-10


def of_another_class(p: np.ndarray, own: np.ndarray) -> bool:
    """Whether a probability is lower in the rows of its own class than in all others, by more than
    chance explains. Then it belongs to another class."""
    mine, others = p[own], p[~own]
    if min(len(mine), len(others)) < FEW:
        return False
    noise = np.sqrt(mine.var() / len(mine) + others.var() / len(others))
    return bool(others.mean() - mine.mean() > max(0.02, 4 * noise))


def about_another_class(column, name: str, by, proba, classes: Sequence) -> str:
    """What to say then.

    by:    the column that tells the class of each row
    proba: how the columns were passed
    """
    others = [c for c in classes if c != name]
    if isinstance(proba, dict):
        hint = "Is it the wrong column?"
    elif len(others) == 1:
        hint = f"If it is that of {others[0]}, say positive={source(others[0])}."
    else:
        order = ", ".join(in_order(classes))
        hint = f"A list goes by the order {order}. A dict can name them: proba={{class: column}}."
    return (
        f"{column!r} should be the probability of {name}, but it is lower in the rows where {by} "
        f"is {name} than in all others. {hint}"
    )
