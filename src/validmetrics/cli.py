"""Command line: validmetrics run --current new.csv --reference train.csv --label target"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

from .data import Dataset
from .report import History, ValidationFailed
from .report.story import why_not_judged
from .suites import SUITES


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A Windows log file may not know every character in a column name.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    with warnings.catch_warnings():
        warnings.showwarning = _say
        return _history(a) if a.command == "history" else _run(a)


def _say(message, *_, **__):
    """On one line, without the code that a warning comes from."""
    print(f"validmetrics: {message}", file=sys.stderr)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validmetrics",
        description="Validate ML data and models.",
        epilog="Exit code 1 means that a check failed. 2 means that the input can't be read, or "
        "that nothing could be judged with it.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _options_of_run(commands.add_parser("run", help="run a suite on data files"))
    trends = commands.add_parser("history", help="draw stored runs as trends")
    trends.add_argument("folder")
    trends.add_argument("--html", required=True)
    trends.add_argument("--name", help="suite name, if the folder holds several")
    return parser


def _options_of_run(run: argparse.ArgumentParser):
    data = run.add_argument_group("data")
    data.add_argument("--current", required=True, help="data to judge")
    data.add_argument("--reference", help="data to compare with")
    data.add_argument("--label")
    data.add_argument("--prediction", help="column holding predictions")
    data.add_argument("--proba", help="column holding the probability of the positive class")
    data.add_argument("--positive", help="positive class")
    data.add_argument(
        "--threshold", type=float, help="probability from which a row counts as positive"
    )
    data.add_argument("--datetime")
    data.add_argument("--index", help="ID column to leave out of the features")
    many = dict(action="append", default=[])
    data.add_argument(
        "--text", **many, metavar="COLUMN", help="column to treat as text (can be repeated)"
    )
    data.add_argument("--task", choices=["classification", "regression"])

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
        **many,
        metavar="CHECK",
        help="a check that has to give a verdict, such as ClassificationQuality. Being skipped "
        "counts as a failure (can be repeated)",
    )

    files = run.add_argument_group("files to write")
    files.add_argument("--html", help="write the report here")
    files.add_argument(
        "--no-examples",
        action="store_false",
        dest="examples",
        help="leave rows of your data out of the report",
    )
    files.add_argument("--json", help="write the results here")
    files.add_argument("--history", help="folder of past runs to add this one to")


def _history(a) -> int:
    try:
        print(f"Saved {History(a.folder).save_html(a.html, a.name)}")
    except (OSError, ValueError) as e:
        return _cant(e)
    return 0


def _cant(reason) -> int:
    """Say why there is no verdict."""
    _say(reason)
    return 2


def _run(a) -> int:
    settings = dict(positive=a.positive, threshold=a.threshold, examples=a.examples)
    try:
        report = SUITES[a.suite]().require(*a.require).run(*_datasets(a), **settings)
        print(repr(report))
        _save(report, a)
    except (OSError, ValueError) as e:
        return _cant(e)
    except KeyError as e:  # a check to require that is not in the suite
        return _cant(e.args[0])
    if a.fail_on == "never":
        return 0
    if not report.judged:
        return _cant(f"Nothing was judged. {why_not_judged(report.results)}")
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


def _datasets(a) -> tuple:
    roles = dict(
        prediction=a.prediction,
        proba=a.proba,
        datetime=a.datetime,
        index=a.index,
        task=a.task,
        text_features=a.text,
    )
    current = Dataset(_read(a.current), a.label, name=Path(a.current).name, **roles)
    if not a.reference:
        return current, None
    df = _read(a.reference)
    # A training file often has no predictions yet; every other role must be there.
    for role in ("prediction", "proba"):
        if roles[role] not in df.columns:
            roles[role] = None
    return current, Dataset(df, a.label, name=Path(a.reference).name, **roles)


def _read(path: str) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext in (".csv", ".tsv", ".txt"):
        return pd.read_csv(path, sep="\t" if ext == ".tsv" else ",")
    if ext in (".parquet", ".pq"):
        try:
            return pd.read_parquet(path)
        except ImportError:
            raise ValueError(f"To read {path}, install pyarrow") from None
    if ext in (".json", ".jsonl"):
        return pd.read_json(path, lines=ext == ".jsonl")
    raise ValueError(f"Can't read {path}: use CSV, TSV, Parquet, JSON or JSONL")


if __name__ == "__main__":
    sys.exit(main())
