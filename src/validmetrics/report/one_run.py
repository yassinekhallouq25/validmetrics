"""One run as a page: its facts, its checks, and what is known about each feature."""

from __future__ import annotations

from typing import Optional

from ..checks.model.base import NO_ANSWER
from ..core import FAIL, WARN, CheckResult
from ..wording import Names, fmt_value, plural
from .gauges import figures, gauges
from .reasons import reason
from .story import same_cause, same_features, story

TIME = "%d %b %Y, %H:%M"


def one_run(report, compact: bool = False) -> dict:
    """What the page needs to show one run. ``compact`` is the layout for a notebook."""
    meta, pages = report.meta, _feature_pages(report)
    names = Names(meta.get("current_name"), meta.get("reference_name"))
    related, causes = same_features(pages), same_cause(pages)
    said = story(report.results, pages, meta.get("unfit"))
    return {
        "title": report.name,
        "facts": [*_facts(meta, names), ["Run", report.created.astimezone().strftime(TIME)]],
        "checks": [_check_page(r, related.get(r.id, {}), causes.get(r.id)) for r in report.results],
        "mode": "report",
        "alone": not meta.get("reference_rows"),  # one dataset, compared with nothing
        "features": pages,
        "story": [names(part) if isinstance(part, str) else part for part in said],
        "doubts": report.doubts,
        "names": [names.of("current"), names.of("reference")],
        "compact": compact,
    }


def _facts(m: dict, names: Names) -> list:
    """The line below the title."""
    facts = []
    if m.get("reference_rows"):
        for side in ("current", "reference"):
            facts.append([names.of(side), f"{m[f'{side}_rows']:,} rows"])
    elif m.get("current_rows"):
        facts.append([m.get("current_name") or "Data", f"{m['current_rows']:,} rows"])
    if m.get("features"):
        facts.append(["Features", f"{m['features']:,}"])
    if m.get("task"):
        facts.append(["Predicts", _target(m)])
    if m.get("positive"):
        facts.append(["Positive class", m["positive"]])
    if m.get("model"):
        facts.append(["Model", m["model"]])
    if m.get("threshold") is not None:
        facts.append(["Threshold", fmt_value(m["threshold"])])
    return facts + [[k, v] for k, v in (m.get("about") or {}).items()]


def predicts(m: dict) -> str:
    """What the model predicts, on one line."""
    positive = m.get("positive")
    return _target(m) + (f". The positive class is {positive}" if positive else "")


def _target(m: dict) -> str:
    what = "a number"
    if m["task"] == "classification":
        what = plural(m["classes"], "class", "classes") if m.get("classes") else "classes"
    return f"{m['label']} ({what})" if m.get("label") else what


def _feature_pages(report) -> dict:
    """Everything the checks said about each feature, problems first."""
    pages = {k: {**v, "notes": []} for k, v in report.features.items()}
    for r in report.results:
        for name, notes in r.features.items():
            page = pages.setdefault(str(name), {"kind": "", "data": None, "notes": []})
            page["notes"] += [
                {"check": r.id, "name": r.name, "text": text, "bad": bool(bad)}
                for text, bad in notes[:4]
            ]
    for page in pages.values():
        page["notes"].sort(key=lambda n: not n["bad"])
    return pages


def _why(r: CheckResult) -> str:
    """Why the problem matters. A score of only some rows is another one than a bad score."""
    unanswered = r.advice.startswith(NO_ANSWER)
    return reason("MissingPredictions" if unanswered else r.id)


def _check_page(r: CheckResult, related: dict, cause: Optional[str]) -> dict:
    metrics, judged = [], gauges(r)
    for k, v in r.metrics.items():
        label, fmt = r.labels.get(k, (k, "num"))
        metrics.append([label, fmt_value(v, fmt)])
    return {
        "id": r.id,
        "name": r.name,
        "aka": r.aka,
        "group": r.group,
        "status": r.status,
        "question": r.question,
        "why": r.names(_why(r)) if r.status in (FAIL, WARN) else "",
        "advice": r.advice,
        "summary": r.summary,
        "weight": r.weight,
        "metrics": metrics,
        "gauges": judged,
        "figures": figures(r.id, r.metrics, r.labels, judged, r.names),
        "fix": r.fix,
        "accept": r.accept,
        "related": list(related.items()),
        "cause": cause,
        "blocks": r.blocks,
        "detail": r.detail,
    }
