"""Command line: validmetrics run --current new.csv --reference train.csv --label target

In production: ``reference`` once, then ``monitor`` for every batch, and ``overdue`` on a schedule.
``dashboard`` shows all of it on one page.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import pandas as pd

from .calc.storage import with_columns
from .calc.values import EXACT
from .data import Dataset
from .data.mixups import counts_rows
from .monitoring import Dashboard, Monitor, Reference
from .monitoring.monitor import overdue
from .report import History, ValidationFailed
from .suites import SUITES
from .version import __version__

SEPARATORS = (",", ";", "\t", "|")
SEPARATED = {".csv": ",", ".tsv": "\t", ".txt": ","}
PACKED = (".gz", ".bz2", ".xz", ".zip")  # what pandas unpacks by itself
# What pandas takes for a gap in a file.
GAPS = {
    *("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN"),
    *("<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"),
}


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A Windows log file may not know every character in a column name.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    with warnings.catch_warnings():
        warnings.showwarning = _say
        try:
            return COMMANDS[a.command](a)
        except (OSError, ValueError) as e:
            return _cant(e)


def _say(message, *_, **__):
    """On one line, without the code that a warning comes from."""
    print(f"validmetrics: {message}", file=sys.stderr)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validmetrics",
        description="Validate ML data and models.",
        epilog="Exit code 1 means that a check failed or that there is an alert. 2 means that the "
        "input can't be read, or that nothing could be judged with it.",
    )
    parser.add_argument("--version", action="version", version=f"validmetrics {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    _options_of_run(commands.add_parser("run", help="run a suite on data files"))
    trends = commands.add_parser("history", help="draw stored runs as trends")
    trends.add_argument("folder")
    trends.add_argument("--html", required=True)
    trends.add_argument("--name", help="suite name, if the folder holds several")
    _options_of_monitoring(commands)
    return parser


def _options_of_monitoring(commands):
    made = commands.add_parser("reference", help="save what batches will be compared with")
    made.add_argument("--data", required=True, help="the training data")
    _roles(made)
    made.add_argument(
        "--every",
        help="how often a batch comes, such as 7D, to learn how much a normal one differs",
    )
    _seen(made, "--data")
    made.add_argument("--rows", type=int, default=10_000, help="how many random rows to keep")
    made.add_argument("--out", required=True, help="the file to write, such as reference.json.gz")

    watch = commands.add_parser("monitor", help="judge the next batch, and say who has to look")
    watch.add_argument("--current", required=True, help="the batch")
    watch.add_argument("--reference", required=True, help="a file that 'reference' wrote")
    watch.add_argument("--history", required=True, help="folder with the results of all batches")
    watch.add_argument("--at", help="the date the batch is for (default: its newest date)")
    watch.add_argument("--every", help="how often a batch comes, such as 7D or 12h")
    watch.add_argument(
        "--after", type=int, default=2, help="failures in a row before an alert (default: 2)"
    )
    watch.add_argument(
        "--escalate",
        type=int,
        help="times in a row before an alert for a check that would fail and only warns, because "
        "of a guess (default: only when it gets worse)",
    )
    watch.add_argument("--html", help="write the report here")
    watch.add_argument("--trends", help="write the page with all batches here")
    _about(watch)
    _without_rows(watch)

    late = commands.add_parser("overdue", help="say when the next batch should be here by now")
    late.add_argument("--history", required=True, help="folder with the results of all batches")
    late.add_argument("--every", required=True, help="how often a batch comes, such as 7D or 12h")

    board = commands.add_parser("dashboard", help="show all models on a page that updates itself")
    board.add_argument(
        "--history", required=True, help="folder with the results, or with one folder per model"
    )
    board.add_argument("--port", type=int, default=8765, help="default: 8765")
    board.add_argument(
        "--host",
        default="127.0.0.1",
        help="who may read it: only this computer (default), or 0.0.0.0 for everybody who can "
        "reach it, without a password",
    )
    board.add_argument(
        "--refresh", type=float, default=15, help="seconds between looks at the folder"
    )
    board.add_argument("--every", help="how often a batch comes, when 'monitor' was not told")
    board.add_argument("--html", help="write the page as it is now to this file, and stop")


def _about(parser):
    parser.add_argument(
        "--about",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help='what to remember about this run, such as "Model version=churn 3" (can be repeated)',
    )


def _without_rows(parser):
    parser.add_argument(
        "--no-examples",
        action="store_false",
        dest="examples",
        help="leave rows of your data out of the report",
    )


def _seen(parser, which: str):
    parser.add_argument(
        "--trained-on",
        choices=["yes", "no"],
        help=f"whether the model learned from the rows of {which}. With no, a drop in quality "
        "always fails",
    )


def _roles(parser):
    """Which column is what."""
    parser.add_argument("--label")
    parser.add_argument("--prediction", help="column holding predictions")
    parser.add_argument("--proba", help="column holding the probability of the positive class")
    parser.add_argument("--positive", help="positive class")
    parser.add_argument(
        "--threshold", type=float, help="probability from which a row counts as positive"
    )
    parser.add_argument("--datetime")
    parser.add_argument("--index", help="ID column to leave out of the features")
    parser.add_argument(
        "--text",
        action="append",
        default=[],
        metavar="COLUMN",
        help="column to treat as text (can be repeated)",
    )
    parser.add_argument("--task", choices=["classification", "regression"])


def _options_of_run(run: argparse.ArgumentParser):
    data = run.add_argument_group("data")
    data.add_argument("--current", required=True, help="data to judge")
    data.add_argument("--reference", help="data to compare with")
    _seen(data, "--reference")
    _roles(data)

    verdict = run.add_argument_group("verdict")
    verdict.add_argument("--suite", choices=sorted(SUITES), default="full")
    verdict.add_argument(
        "--fail-on",
        choices=["fail", "warn", "never"],
        default="fail",
        help="when to exit with code 1 (default: fail)",
    )
    verdict.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="CHECK",
        help="a check that has to give a verdict, such as ClassificationQuality. Being skipped "
        "counts as a failure (can be repeated)",
    )

    files = run.add_argument_group("files to write")
    files.add_argument("--html", help="write the report here")
    _without_rows(files)
    _about(files)
    files.add_argument("--json", help="write the results here")
    files.add_argument("--history", help="folder of past runs to add this one to")


def _history(a) -> int:
    print(f"Saved {History(a.folder).save_html(a.html, a.name)}")
    return 0


def _reference(a) -> int:
    df = _File(a.data).table(_answers(a))
    data = Dataset(df, a.label, name=Path(a.data).name, trained_on=_trained_on(a), **_given(a))
    settings = dict(every=a.every, rows=a.rows, positive=a.positive, threshold=a.threshold)
    print(f"Saved {Reference(data, **settings).save(a.out)}")
    return 0


def _monitor(a) -> int:
    settings = dict(every=a.every, after=a.after, escalate=a.escalate, examples=a.examples)
    monitor = Monitor(a.reference, history=a.history, **settings)
    # As in the reference, because every batch has to be read the same way.
    known = monitor.reference.dataset
    answers = [known.label, known.prediction, *known.proba_columns, known.datetime]
    batch = _File(a.current, known.df.columns).table(answers, known.df)
    result = monitor.check(batch, at=a.at, about=_remembered(a.about))
    print(result.message())
    if a.html:
        print(f"Saved {result.report.save_html(a.html)}")
    if a.trends:
        print(f"Saved {monitor.save_html(a.trends)}")
    return 1 if result.alerts else 0


def _overdue(a) -> int:
    said = overdue(History(a.history), a.every)
    print(said or "The last batch came in time.")
    return 1 if said else 0


def _dashboard(a) -> int:
    if not Path(a.history).is_dir():
        raise ValueError(f"There is no folder {a.history}")
    board = Dashboard(a.history, every=a.every)
    if a.html:
        print(f"Saved {board.save_html(a.html)}")
    else:
        board.serve(a.port, a.host, refresh=a.refresh)
    return 0


def _remembered(pairs: list) -> dict:
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--about needs a name and a value, such as Version=3, not {pair}")
    return dict(pair.split("=", 1) for pair in pairs)


def _cant(reason) -> int:
    """Say why there is no verdict."""
    _say(reason)
    return 2


def _run(a) -> int:
    settings = dict(positive=a.positive, threshold=a.threshold, examples=a.examples)
    settings["about"] = _remembered(a.about)
    try:
        report = SUITES[a.suite]().require(*a.require).run(*_datasets(a), **settings)
        print(repr(report))
        _save(report, a)
    except KeyError as e:  # a check to require that is not in the suite
        return _cant(e.args[0])
    if a.fail_on == "never":
        return 0
    if not report.judged:
        return _cant(f"Nothing was judged. {report.why_not_judged}")
    try:
        report.raise_if_failed(warnings=a.fail_on == "warn")
    except ValidationFailed:
        return 1
    return 0


def _save(report, a):
    if a.html:
        print(f"Saved {report.save_html(a.html)}")
    if a.json:
        report.to_json(a.json)
    if a.history:
        History(a.history).add(report)


def _given(a) -> dict:
    """The roles of the columns, but for the label."""
    return dict(
        prediction=a.prediction,
        proba=a.proba,
        datetime=a.datetime,
        index=a.index,
        task=a.task,
        text_features=a.text,
    )


def _datasets(a) -> tuple:
    roles, files = _given(a), [_File(path) for path in (a.current, a.reference) if path]
    codes = _Codes.all_of([file.codes(_answers(a)) for file in files])
    now, *old = (file.as_written(codes) for file in files)
    current = Dataset(now, a.label, name=Path(a.current).name, **roles)
    if not old:
        return current, None
    df = old[0]
    # A training file often has no predictions yet; every other role must be there.
    for role in ("prediction", "proba"):
        if roles[role] not in df.columns:
            roles[role] = None
    name = Path(a.reference).name
    return current, Dataset(df, a.label, name=name, trained_on=_trained_on(a), **roles)


def _trained_on(a) -> Optional[bool]:
    return None if a.trained_on is None else a.trained_on == "yes"


def _answers(a) -> list:
    """The columns where NA is a gap and 01 a number, whatever else is in them."""
    return [a.label, a.prediction, a.proba, a.datetime]


class _Codes(NamedTuple):
    """Columns that pandas would not read as they are written."""

    zeros: set  # codes such as 01234, which are no number
    na: set  # short codes, among which NA is Namibia or North America, and no gap

    @classmethod
    def all_of(cls, several: list) -> _Codes:
        return cls(*(set().union(*columns) for columns in zip(*several)))

    @classmethod
    def of(cls, texts: pd.DataFrame, but: list) -> _Codes:
        """``texts``: every cell as text. ``but``: columns to leave out."""
        found = {c: _written(texts[c]) for c in texts if c not in but}
        return cls({c for c, (z, _) in found.items() if z}, {c for c, (_, n) in found.items() if n})


def _written(s: pd.Series) -> tuple:
    """(whether a column has codes such as 01234, whether NA is one of its codes)."""
    known = pd.Series(s.dropna().unique(), dtype=object)
    known = known[known.map(lambda v: isinstance(v, str))].astype(str)
    said = known[~known.isin(GAPS)]
    if not len(said):
        return False, False
    zeros = said.str.fullmatch(r"\d+").all() and said.str.match(r"0\d").any()
    short = said.str.fullmatch(r"[A-Z]{2,5}").all() and not {*said} <= {
        "YES",
        "NO",
        "TRUE",
        "FALSE",
    }
    return bool(zeros), bool(short and known.eq("NA").any())


class _File:
    """A file with data, and how its cells are written when it is one of texts."""

    def __init__(self, path: str, known=()):
        """known: columns to keep, whatever they are"""
        try:
            self.df, self.texts = _read(path), None
        except ValueError as e:  # with two files, people have to know which one
            raise e if path in str(e) else ValueError(f"Can't read {path}: {e}") from None
        if not len(self.df):
            raise ValueError(f"{path} has no rows")
        if _ending(path) in SEPARATED:
            self.texts = pd.read_csv(path, **_layout(path), dtype=str, keep_default_na=False)
            # pandas writes its index into a CSV file as a first column without a name.
            first = self.df.columns[0]
            made_up = str(first).startswith("Unnamed: ") and first not in known
            if made_up and counts_rows(self.df[first], first):
                self.df = self.df.drop(columns=first)

    def codes(self, but: list) -> _Codes:
        return _Codes.of(self.df if self.texts is None else self.texts, but)

    def table(self, but: list, known: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """``known``: a table that decides for the columns that it has."""
        codes = self.codes(but)
        if known is not None:
            theirs = _Codes.of(known, but)
            gaps = {c for c in known if known[c].isna().any()}  # where NA may have been one
            codes = _Codes(
                {c for c in codes.zeros if c not in known} | theirs.zeros,
                {c for c in codes.na if c not in gaps} | theirs.na,
            )
        return self.as_written(codes)

    def as_written(self, codes: _Codes) -> pd.DataFrame:
        if self.texts is None:
            return self.df
        new = {}
        for c in self.df:
            s = self.texts[c]
            if c in codes.zeros and s[~s.isin(GAPS)].str.fullmatch(r"\d+").all():
                new[c] = s.where(~s.isin(GAPS))
            elif c in codes.na and s.eq("NA").any():
                new[c] = s.where(~s.isin(GAPS - {"NA"}))
        return with_columns(self.df, new)


def _ending(path: str) -> str:
    """Such as .csv, also for data.csv.gz."""
    name = Path(path)
    return Path(name.stem if name.suffix.lower() in PACKED else name).suffix.lower()


def _read(path: str) -> pd.DataFrame:
    ext = _ending(path)
    if ext in SEPARATED:
        return _read_text(path)
    if ext in (".parquet", ".pq"):
        try:
            return pd.read_parquet(path)
        except ImportError:
            raise ValueError(f"To read {path}, install pyarrow") from None
    if ext in (".json", ".jsonl"):
        return pd.read_json(path, lines=ext == ".jsonl")
    raise ValueError(f"Can't read {path}: use CSV, TSV, Parquet, JSON or JSONL")


@lru_cache(maxsize=8)
def _known_layout(path: str, changed: int) -> dict:
    """How a file of text is written, as ``pd.read_csv`` wants to know it. ``changed`` is when the
    file was, so that a new one is looked at again."""
    how = {"encoding": "utf-8", "sep": SEPARATED[_ending(path)]}
    try:
        _split_by(path, how)
        for _ in pd.read_csv(path, **how, dtype=str, chunksize=100_000):
            pass
    except UnicodeError:  # Excel writes this on Windows in Western Europe
        how["encoding"] = "cp1252"
        if str(_names(path, how)[0]).startswith(("ÿþ", "þÿ")):  # and this as "Unicode text"
            how["encoding"] = "utf-16"
        else:
            _say(f"{path} is not in UTF-8, so it was read as Windows-1252")
        _split_by(path, how)
    if how["sep"] == ";":
        cells = pd.read_csv(path, **how, dtype=str, nrows=10_000).stack()
        if cells.str.fullmatch(r"-?\d+,\d+").sum() > cells.str.fullmatch(r"-?\d+\.\d+").sum():
            how["decimal"] = ","
    return how


def _layout(path: str) -> dict:
    return _known_layout(path, Path(path).stat().st_mtime_ns)


def _split_by(path: str, how: dict):
    """Another sign between the columns, when the first line has only that. Excel writes a semicolon
    where 1.5 is 1,5."""
    names = _names(path, how)
    other = next((char for char in SEPARATORS if char in names[0]), None)
    if len(names) == 1 and other:
        how["sep"] = other


def _names(path: str, how: dict) -> list:
    """What is in the first line."""
    first = dict(header=None, nrows=1, dtype=str, keep_default_na=False)
    return [*pd.read_csv(path, **how, **first).iloc[0]]


def _read_text(path: str) -> pd.DataFrame:
    how = _layout(path)
    names = _names(path, how)
    twice = next((name for name in names if name and names.count(name) > 1), None)
    if twice:  # pandas would call the second one "label.1", and the first one would count
        raise ValueError(f"{path} has more than one column called {twice!r}. Rename them")
    df = pd.read_csv(path, **how)
    long = [c for c in df if df[c].dtype == float and (df[c].abs() >= EXACT).any()]
    if long:  # with one gap, pandas makes floats of long IDs, which don't know their last digits
        texts = pd.read_csv(path, **how, dtype=str)
        df = with_columns(df, {c: _whole(texts[c]) for c in long})
    return df


def _whole(texts: pd.Series) -> Optional[pd.Series]:
    """Whole numbers with all their digits. None when some are something else, such as 1e300."""
    if not texts.dropna().str.fullmatch(r"\s*[+-]?\d+\s*").all():
        return None
    return pd.Series([None if pd.isna(t) else int(t) for t in texts], texts.index, object)


COMMANDS = {
    "run": _run,
    "history": _history,
    "reference": _reference,
    "monitor": _monitor,
    "overdue": _overdue,
    "dashboard": _dashboard,
}


if __name__ == "__main__":
    sys.exit(main())
