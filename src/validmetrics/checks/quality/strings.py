"""Data quality of strings: types, spelling, symbols, encoding and length."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd
from pandas.api import types as pt

from ...calc.counts import histogram
from ...calc.damage import find_damage, unusual_symbols
from ...calc.kinds import CAT, NUM, TEXT
from ...calc.placeholders import can_be_a_gap, is_a_gap, named_by_signs, only_punctuation
from ...calc.spelling import likely_typos, spelling, surely_the_same
from ...calc.values import (
    changed_as_numbers,
    lost_as_numbers,
    stored_as_numbers,
    strings,
    with_places,
)
from ...core import FAIL, WARN, Condition, Coverage, Measured, Shown, eq, lte
from ...display import blocks as B
from ...display.examples import Rows, marked
from ...errors import NotApplicable, Unavailable
from ...snippets import replacing, source
from ...wording import MAY_DIFFER, fmt_value, plural, says, says_or_may
from .base import FEW, DataCheck, with_role


class _StringCheck(DataCheck):
    """About the features that are stored as strings, and the label when it is."""

    finds_rows = True

    roles: tuple = ("label",)  # columns to look at besides the features

    def _columns(self, ctx, kinds: tuple = (CAT, TEXT), skip_categories: bool = False):
        """(column, its values as strings by position) for each of them.

        skip_categories: leave out those with the type category, where someone chose the values
        """
        ds, some = ctx.current, False
        for c in [*ds.features, *with_role(self, ds, *self.roles)]:
            s = ds.df[c]
            if pt.is_numeric_dtype(s) or s.isna().all():
                continue
            if skip_categories and isinstance(s.dtype, pd.CategoricalDtype):
                continue
            if (ctx.kinds.get(c) or ds.kind(c)) in kinds:
                some = True
                yield c, strings(with_places(s))
        if not some:
            raise NotApplicable("Needs a column of strings")


def _repeats_header(df: pd.DataFrame) -> np.ndarray:
    """True for each row that has the names of the columns as its values."""
    texts = [c for c in df if not pt.is_numeric_dtype(df[c])]
    if len(texts) < max(2, 0.8 * df.shape[1]):  # such a row makes every column a text
        return np.zeros(len(df), dtype=bool)
    same = [[isinstance(v, str) and v == str(c) for v in df[c]] for c in texts]
    return np.sum(same, axis=0) >= max(2, 0.8 * df.shape[1])


# A number such as 12,50 or 1.234,50 or 1 234,50.
COMMA = r"[-+]?(?:\d{1,3}(?:[\s.]\d{3})+|\d+),\d+"
WITH_COMMA = "text, because of the comma"
# A number such as $1,234.50, 12% or 1.234,50 €.
_MONEY = r"(?:[$€£¥₹]|USD|EUR|GBP|CHF)"
_SIGNED = rf"[-+]?(?:{_MONEY}\s*)?[-+]?%s(?:\s*(?:{_MONEY}|%%))?"
POINT = _SIGNED % r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
SIGNED_COMMA = _SIGNED % COMMA.replace("[-+]?", "")
SIGNS = r"[$€£¥₹%%\s%s]|USD|EUR|GBP|CHF"  # what to take out of them
UNITS = (r"\$|USD", "€|EUR", "£|GBP", "¥", "₹", "CHF", "%")
WITH_SIGN, WITH_BOTH = "text, because of the signs", "text, because of the signs and the comma"
DRESSED = (WITH_COMMA, WITH_SIGN, WITH_BOTH)


class _Mixed(NamedTuple):
    column: Any
    numbers: float  # share of the values that are numbers
    stored: str  # how the rarer values are stored when all are numbers: as 'text' or 'numbers'.
    # Or one of DRESSED
    rarer: list  # the most common values of the rarer type
    lost: list  # the most common ones that would not survive if all became numbers


class MixedTypes(_StringCheck):
    name = "Mixed types"
    aka = "mixed data types, numbers stored as text"
    question = "Does a column mix numbers and words, or store some of its numbers as text?"
    advice = (
        "Look for placeholders such as 'unknown' in a numeric column, then parse the column to one "
        "type. To a model, the number 1 and the text '1' are two categories."
    )
    labels = {
        "mixed_columns": ("Columns with mixed types", "int"),
        "header_rows": ("Rows that repeat the column names", "int"),
    }

    def default_conditions(self, found):
        return [Condition(k, eq(0), WARN) for k in ("mixed_columns", "header_rows")]

    def measure(self, ctx):
        columns, cells, numeric = [], {}, []
        header, size = _repeats_header(ctx.current.df), len(ctx.current)
        for c, t in self._columns(ctx, skip_categories=True):
            if header.any():  # it makes a text of every number in the file
                cells[c], t = header, t[~header[t.index]]
                if len(t) and not lost_as_numbers(t).any():
                    numeric.append(c)
                    continue
            is_number = pd.to_numeric(t, errors="coerce").notna()
            as_number = is_number & stored_as_numbers(with_places(ctx.current.df[c]))
            as_text, share = is_number & ~as_number, float(is_number.mean())
            stored = ""
            if t.nunique() > FEW and (comma := t.str.fullmatch(COMMA)).any():
                if (comma | is_number).mean() >= 0.95 and comma.mean() >= 0.2:
                    # With three digits after each comma, 1,200 can also be 1200.
                    unsure = t[comma][t[comma].str.fullmatch(r".*,\d{3}")]
                    odd = t[comma]
                    others = t[~comma & (~is_number | t.str.contains(".", regex=False))]
                    lost = unsure if len(unsure) == len(odd) else others
                    common = (list(some.value_counts().index[:4]) for some in (odd, lost))
                    columns.append(_Mixed(c, share, WITH_COMMA, *common))
                    cells[c] = marked(odd.index, len(ctx.current))
                    continue
            if t.nunique() > FEW and (way := self._signed(t, is_number)):
                stored, odd, lost = way
                common = (list(some.value_counts().index[:4]) for some in (odd, lost))
                columns.append(_Mixed(c, share, stored, *common))
                cells[c] = marked(odd.index, size)
                continue
            if 0 < share < 1 and t.nunique() > FEW:  # with few, they are codes
                odd = t[~is_number] if share >= 0.5 else t[is_number]
            elif as_number.any() and as_text.any():
                stored = "text" if as_text.sum() <= as_number.sum() else "numbers"
                odd = t[as_text] if stored == "text" else t[as_number]
            else:
                continue
            lost = t[~as_number & lost_as_numbers(t) | self._changed(ctx.current.df[c], t)]
            common = (list(some.value_counts().index[:4]) for some in (odd, lost))
            columns.append(_Mixed(c, share, stored, *common))
            cells[c] = marked(odd.index, size) | header
        rows = Rows.with_cells(size, cells) if cells else None
        metrics = {"mixed_columns": len(columns), "header_rows": int(header.sum())}
        return Measured(metrics, rows, columns=columns, numeric=numeric)

    @staticmethod
    def _signed(t: pd.Series, is_number: pd.Series) -> Optional[tuple]:
        """(how they are stored, those values, those that can't become numbers with the others) when
        nearly all values are numbers and some have signs such as $, % or a comma for thousands."""
        for stored, form in ((WITH_SIGN, POINT), (WITH_BOTH, SIGNED_COMMA)):
            odd = t.str.fullmatch(form) & ~is_number
            if not odd.any() or (odd | is_number).mean() < 0.95:
                continue
            # 12% is not 12 when others have no sign, and 1.5 is not 15 without its point.
            part, point = t.str.contains("%", regex=False), t.str.contains(".", regex=False)
            lost = ~odd & ~is_number & lost_as_numbers(t)
            lost |= is_number & (part.any() | (stored == WITH_BOTH) & point)
            if part[odd].any() and not part[odd].all():
                lost |= odd
            if sum(t[odd].str.contains(unit, regex=True).any() for unit in UNITS) > 1:
                lost |= odd  # $5 is not £5
            if not t[odd].str.contains(r"[^-+\d,]|,.*,", regex=True).any():
                lost |= odd  # 1,200 alone can be 1200, and also 1.2
            return stored, t[odd], t[lost]
        return None

    @staticmethod
    def _changed(s: pd.Series, t: pd.Series) -> pd.Series:
        """True for each value that the code would change, or make the same as another text.

        s, t: the column, and its values as strings by position
        """
        s = with_places(s)
        now = pd.to_numeric(s, errors="coerce")
        texts = t[now.notna() & ~stored_as_numbers(s)]
        ways = texts.groupby(now[texts.index]).transform("nunique")  # such as 1.1 and 1.10
        return changed_as_numbers(s, now) | (ways > 1).reindex(t.index, fill_value=False)

    def show(self, found):
        n, header, fix = found.metrics["header_rows"], "", []
        if n:
            header = f"{says(n, 'row', 'repeat')} the column names, such as where two files were "
            header += "joined."
            if found.numeric:
                one = f"df[{source(found.numeric[0])}]"
                fix = [f"df = df[{one}.astype(str) != {source(str(found.numeric[0]))}]"]
                fix.append(f"for c in {source(found.numeric)}:\n    df[c] = pd.to_numeric(df[c])")
        if not found.columns:
            title = "Rows that repeat the column names"
            return Shown(header or "Every column has one type.", rows=title, fix="\n".join(fix))
        rows = [
            [str(c), share, ", ".join(rarer) + (f" (as {stored})" if stored else "")]
            for c, share, stored, rarer, _ in found.columns
        ]
        cols = [("Column", "feature"), ("Numeric share", "pct"), ("Unusual values", "str")]
        comma = sum(c.stored == WITH_COMMA for c in found.columns)
        signed = [c for c in found.columns if c.stored in (WITH_SIGN, WITH_BOTH)]
        twice = sum(bool(c.stored) for c in found.columns) - comma - len(signed)
        words = len(found.columns) - twice - comma - len(signed)
        lossy = [c for c in found.columns if (c.numbers >= 0.5 or c.stored in DRESSED) and c.lost]
        such = ", ".join(f"{c.column} ({c.lost[0]!r})" for c in lossy)
        note = f"There is no code for what would lose values as numbers: {such}."
        return Shown(
            [
                header,
                f"{says(words, 'column', 'mix')} numbers and words." if words else "",
                f"{says(twice, 'column', 'store')} some numbers as text." if twice else "",
                f"{says(comma, 'column', 'write')} numbers with a comma, so they are only text."
                if comma
                else "",
                f"{says(len(signed), 'column', 'write')} numbers in a way such as "
                f"{signed[0].rarer[0]}, so they are only text."
                if signed
                else "",
            ],
            [B.table("Mixed columns", cols, rows, note if lossy else "")],
            {
                str(c.column): [(self._note(c, values), True)]
                for c, (*_, values) in zip(found.columns, rows)
            },
            rows="Rows with the rarer type",
            fix="\n".join(filter(None, [*fix, *map(self._parsed, found.columns[:6])])),
        )

    @staticmethod
    def _note(c: _Mixed, values: str) -> str:
        if c.stored == WITH_COMMA:
            return f"Numbers with a comma are only text, such as {', '.join(c.rarer)}"
        if c.stored in DRESSED:
            return f"Numbers with signs are only text, such as {', '.join(c.rarer)}"
        what = "Stores some numbers as text" if c.stored else "Mixes numbers and words"
        return f"{what}, such as {values}"

    @staticmethod
    def _parsed(c: _Mixed) -> str:
        """Code that makes the column all numbers, when nothing gets lost."""
        one = f"df[{source(c.column)}]"
        if c.stored == WITH_SIGN and not c.lost:
            signs = SIGNS % ","
            plain = f'{one}.astype(str).str.replace(r"{signs}", "", regex=True)'
            return f'{one} = pd.to_numeric({plain}, errors="coerce")'
        if c.stored in (WITH_COMMA, WITH_BOTH) and not c.lost:
            signs = r"[\s.]" if c.stored == WITH_COMMA else SIGNS % "."
            plain = f'{one}.astype(str).str.replace(r"{signs}", "", regex=True)'
            return f'{one} = pd.to_numeric({plain}.str.replace(",", "."), errors="coerce")'
        return "" if c.lost else f'{one} = pd.to_numeric({one}, errors="coerce")'


class _Variants(NamedTuple):
    column: str
    spellings: dict  # {the spelling: how often}, the most common ones first
    rows: int
    sure: bool  # whether they can only mean the same


class _Typo(NamedTuple):
    column: str
    value: str
    rows: int
    right: str  # the common value that it looks like


class SpellingVariants(_StringCheck):
    name = "Spelling variants"
    aka = "string mismatch, typos"
    question = "Is one category written several ways?"
    advice = (
        "Where they mean the same, write them the same way at the source. Otherwise the model sees "
        "several categories instead of one."
    )
    labels = {
        "variant_groups": ("Categories with several spellings", "int"),
        "likely_typos": ("Rare values one letter away from a common one", "int"),
    }
    MOST = 5000  # spellings to compare in a column

    def default_conditions(self, found):
        return [Condition(k, eq(0), WARN) for k in ("variant_groups", "likely_typos")]

    def measure(self, ctx):
        variants, typos, cells, merged, seen, left_out = [], [], {}, {}, 0, {}
        for c, t in self._columns(ctx, (CAT,)):
            counts, rarer = t[~is_a_gap(t)].value_counts(), []  # 'N/A' is no spelling of 'NA'
            if len(counts) > self.MOST:
                left_out[c] = f"more than {self.MOST:,} different values"
                continue
            seen += 1
            for _, group in counts.groupby(counts.index.map(spelling)):
                if len(group) == 1:
                    continue
                usual, sure = " ".join(group.idxmax().split()), surely_the_same(group.index)
                others = [v for v in group.index if v != usual]
                rarer += others
                if sure:
                    merged.setdefault(c, {}).update(dict.fromkeys(others, usual))
                top = group.sort_values(ascending=False).head(6)
                variants.append(_Variants(str(c), top.to_dict(), int(group.sum()), sure))
            slips = {v: right for v, right in likely_typos(counts).items() if v not in rarer}
            typos += [_Typo(str(c), v, int(counts[v]), right) for v, right in slips.items()]
            rarer += slips
            if rarer:
                cells[c] = marked(t.index[t.isin(rarer)], len(ctx.current))
        variants.sort(key=lambda v: -v.rows)
        typos.sort(key=lambda t: -t.rows)
        return Measured(
            {"variant_groups": len(variants), "likely_typos": len(typos)},
            Rows.with_cells(len(ctx.current), cells) if cells else None,
            Coverage("category column", seen, left_out),
            variants=variants,
            merged=merged,
            typos=typos,
        )

    @staticmethod
    def _note(sure: bool) -> str:
        return f"The same category {'is' if sure else 'may be'} written several ways"

    def show(self, found):
        n, sure = len(found.variants), sum(v.sure for v in found.variants)
        slips, notes = self._typos(found.typos)
        if not n:
            said = "Each category has one spelling." if not slips else ""
            return Shown([said, *slips[:1]], slips[1:], notes, rows="Rows with a likely typo")
        rows = [
            [
                *(v.column, ", ".join(f"'{word}' ({k:,})" for word, k in v.spellings.items())),
                *(v.rows, "no" if v.sure else "yes"),
            ]
            for v in found.variants
        ]
        cols = [("Column", "feature"), ("Spellings (rows)", "str"), ("Rows", "int")]
        cols, note = [*cols, ("Check first", "str")], MAY_DIFFER
        if sure == n:
            cols, rows, note = cols[:-1], [r[:-1] for r in rows], ""
        ways = "under several spellings"
        in_turn = sorted(found.variants, key=lambda v: v.sure)  # a sure one replaces the others
        for v in in_turn:
            notes[v.column] = [(self._note(v.sure), True)]
        return Shown(
            [says_or_may(sure, n - sure, "category", "appear", ways, "categories"), *slips[:1]],
            [B.table("Variants found", cols, rows, note), *slips[1:]],
            notes,
            rows="Rows with another spelling",
            fix=replacing({c: v for c, v in found.merged.items() if len(v) <= 20}),
        )

    @staticmethod
    def _typos(typos: list) -> tuple:
        """([a sentence, a table], notes for the features), when there are any."""
        if not typos:
            return [], {}
        top, n = typos[0], len(typos)
        said = f"{plural(n, 'rare value')} {'looks' if n == 1 else 'look'} like a typo, "
        said += f"such as '{top.value}' for '{top.right}'."
        head = [("Column", "feature"), ("Value", "str"), ("Rows", "int"), ("Looks like", "str")]
        note = "Look before you replace them. Two real names can also differ by one letter."
        table = B.table("Likely typos", head, [list(t) for t in typos], note)
        return [said, table], {
            t.column: [("Some rare values look like a typo", True)] for t in typos
        }


class _Junk(NamedTuple):
    column: str
    share: float  # of the rows
    values: list  # the most common ones


class JunkText(_StringCheck):
    name = "Symbols only"
    aka = "special characters"
    question = "Do any text values contain nothing but symbols?"
    advice = (
        "Treat them as missing, unless they mean something here. Values such as '!!!' or "
        "'###' usually come from broken forms or encodings."
    )
    labels = {
        "max_junk_share": ("Highest share of symbol-only values", "pct"),
        "affected_columns": ("Columns affected", "int"),
    }

    def default_conditions(self, found):
        return [Condition("max_junk_share", lte(0.001), WARN)]

    def measure(self, ctx):
        columns, cells = [], {}
        for c, t in self._columns(ctx):
            hit = t[only_punctuation(t) & ~can_be_a_gap(t)]
            if len(hit) and not named_by_signs(t):
                common = list(hit.value_counts().index[:5])
                columns.append(_Junk(str(c), len(hit) / len(ctx.current), common))
                cells[c] = marked(hit.index, len(ctx.current))
        columns.sort(key=lambda c: -c.share)
        most = columns[0].share if columns else 0.0
        metrics = {"max_junk_share": most, "affected_columns": len(columns)}
        rows = Rows.with_cells(len(ctx.current), cells) if columns else None
        return Measured(metrics, rows, columns=columns)

    def show(self, found):
        if not found.columns:
            return Shown("No symbol-only values.")
        rows = [[c, share, ", ".join(map(repr, values))] for c, share, values in found.columns]
        cols = [("Column", "feature"), ("Share of rows", "pct"), ("Examples", "str")]
        return Shown(
            f"{says(len(rows), 'column', 'have')} values made only of symbols.",
            [B.table("Symbol-only values", cols, rows)],
            {r[0]: [(f"Has symbol-only values such as {r[2]}", True)] for r in rows},
            rows="Rows with only symbols",
        )


class _Lengths(NamedTuple):
    column: str
    share: float  # of the values
    shortest: float  # the usual range
    longest: float
    examples: list


class StringLengths(_StringCheck):
    name = "Unusual text lengths"
    aka = "string length out of bounds"
    question = "Are any values much longer or shorter than the rest of their column?"
    advice = (
        "Look at the shortest and the longest values. Very short ones are often cut off, "
        "and very long ones often hold two fields merged into one."
    )
    labels = {
        "max_odd_share": ("Highest share of unusual lengths", "pct"),
        "affected_columns": ("Columns affected", "int"),
    }

    def default_conditions(self, found):
        return [Condition("max_odd_share", lte(0.01), WARN)]

    def measure(self, ctx):
        columns, cells, sizes, judged = [], {}, {}, 0
        for c, t in self._columns(ctx, skip_categories=True):
            if t.nunique() < 20:  # with few categories, a long name is just a long name
                continue
            judged += 1
            size = np.log1p(t.str.len().to_numpy(dtype=float))  # lengths vary by ratio
            q1, q3 = np.quantile(size, [0.25, 0.75])
            reach = max(3 * (q3 - q1), np.log(2))
            odd = (size < q1 - reach) | (size > q3 + reach)
            if odd.any():
                usual = float(np.expm1(max(0, q1 - reach))), float(np.expm1(q3 + reach))
                columns.append(_Lengths(str(c), float(odd.mean()), *usual, list(t[odd].iloc[:3])))
                sizes[str(c)] = histogram(t.str.len(), None, NUM)
                cells[c] = marked(t.index[odd], len(ctx.current))
        if not judged:
            raise Unavailable("Needs a column of strings with at least 20 different values")
        columns.sort(key=lambda c: -c.share)
        most = columns[0].share if columns else 0.0
        metrics = {"max_odd_share": most, "affected_columns": len(columns)}
        rows = Rows.with_cells(len(ctx.current), cells) if columns else None
        return Measured(metrics, rows, columns=columns, sizes=sizes)

    def show(self, found):
        if not found.columns:
            return Shown("Text lengths look regular.")
        rows = []
        for c in found.columns:
            some = (repr(v if len(v) <= 40 else v[:37] + "...") for v in c.examples)
            usual = f"{c.shortest:.0f} to {c.longest:.0f}"
            rows.append([c.column, c.share, usual, ", ".join(some)])
        cols = [
            ("Column", "feature"),
            ("Share of values", "pct"),
            ("Usual length", "str"),
            ("Examples", "str"),
        ]
        worst = found.columns[0].column
        return Shown(
            f"{says(len(rows), 'column', 'have')} values of unusual length.",
            [
                B.dist(f"Letters in each value of {worst}", found.sizes[worst]),
                B.table("Unusual lengths", cols, rows),
            ],
            {c.column: [("Has values of unusual length", c.share > 0.01)] for c in found.columns},
            rows="Rows with an unusual length",
        )


class _Damage(NamedTuple):
    column: str
    problem: str
    share: float  # of the values
    examples: list


class _Symbol(NamedTuple):
    column: str
    symbol: str
    name: str
    share: float  # of the values


class BrokenText(_StringCheck):
    name = "Broken characters"
    aka = "special characters, encoding"
    question = "Did encoding or export problems damage any text?"
    advice = (
        "Fix how the data is read (usually encoding='utf-8') instead of cleaning the damage "
        "afterwards."
    )
    SAMPLE = 20000  # values to look at in each column
    roles = ("label", "index")  # a spreadsheet damages long IDs
    labels = {
        "broken_share": ("Highest share of damaged values in a column", "pct"),
        "affected_columns": ("Columns affected", "int"),
    }

    def default_conditions(self, found):
        return [
            Condition("broken_share", lte(0.002), WARN),
            Condition("broken_share", lte(0.05), FAIL),
        ]

    def measure(self, ctx):
        damage, symbols, shares, cells, size = [], [], {}, {}, len(ctx.current)
        for c, t in self._columns(ctx):
            t = ctx.sample(t, self.SAMPLE)
            if t.empty:
                continue
            found, broken = find_damage(t)
            shares[c] = float(broken.mean())
            if broken.any():
                cells[c] = marked(t.index[broken], size)
            damage += [_Damage(str(c), *one) for one in found]
            symbols += [_Symbol(str(c), *one) for one in unusual_symbols(t)]
        damage.sort(key=lambda d: -d.share)
        symbols.sort(key=lambda s: -s.share)
        shares = {c: v for c, v in shares.items() if v}
        return Measured(
            {
                "broken_share": max(shares.values(), default=0.0),
                "affected_columns": len(shares),
            },
            Rows.with_cells(size, cells),
            shares=shares,
            damage=damage,
            symbols=symbols,
            in_a_sample=size > self.SAMPLE,
        )

    def show(self, found):
        blocks, column = [], ("Column", "feature")
        if found.damage:
            cols = [("Problem", "str"), ("Share of values", "pct"), ("Examples", "str")]
            rows = [[*d[:3], ", ".join(map(repr, d.examples))] for d in found.damage]
            blocks.append(B.table("Damage found", [column, *cols], rows))
        if found.symbols:
            cols = [("Symbol", "str"), ("Name", "str"), ("Share of values", "pct")]
            rows = [list(s) for s in found.symbols]
            blocks.append(B.table("Unusual symbols", [column, *cols], rows, limit=15))
        n = len(found.shares)
        misread = any(d.problem == "Wrong encoding" for d in found.damage)
        worst = found.damage[0] if n else None
        such = f"{worst.problem} in {worst.column}: {worst.examples[0]!r}." if n else ""
        return Shown(
            [f"{says(n, 'column', 'have')} damaged text." if n else "No damaged text.", such],
            blocks,
            {
                str(c): [(f"{fmt_value(v, 'pct')} of values have damaged text", v > 0.002)]
                for c, v in found.shares.items()
            },
            rows="Rows with damaged text",
            rows_note=f"Looked for in {self.SAMPLE:,} random rows." if found.in_a_sample else "",
            fix='df = pd.read_csv(path, encoding="utf-8")' if misread else "",
        )
