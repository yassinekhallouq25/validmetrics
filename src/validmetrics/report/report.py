"""The results of one run, as a page, a table or JSON."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd

from ..core.results import CheckResult
from ..core.status import ERROR, FAIL, INFO, ONE, ORDER, SKIP, WARN, WORDS
from .export import as_data
from .one_run import one_run, predicts
from .page import iframe, render, save_text
from .story import why_not_judged


class ValidationFailed(AssertionError):
    """Raised by ``Report.raise_if_failed``."""


class Report:
    """The results of one run. Displays itself as a widget in notebooks."""

    def __init__(
        self,
        name: str,
        results: List[CheckResult],
        meta: dict,
        created: Optional[datetime] = None,
        features: Optional[dict] = None,
    ):
        self.name = name
        self.results = results
        self.meta = meta
        self.features = features or {}
        self.created = created or datetime.now(timezone.utc)

    # ---- verdict ----

    @property
    def counts(self) -> dict:
        return {s: sum(r.status == s for r in self.results) for s in ORDER}

    @property
    def status(self) -> str:
        """The most serious status: fail, error, warn, pass, info or skip."""
        found = {r.status for r in self.results}
        return next((s for s in ORDER if s in found), SKIP)

    @property
    def judged(self) -> int:
        """How many checks gave a verdict. The others were skipped or have no limit."""
        return sum(r.status not in (SKIP, INFO) for r in self.results)

    @property
    def why_not_judged(self) -> str:
        """The reason when no check gave a verdict, and empty when one did."""
        return "" if self.judged else why_not_judged(self.results, self.meta.get("unfit"))

    @property
    def passed(self) -> bool:
        """True when something was judged and nothing failed or crashed. Warnings do not count."""
        return self.judged > 0 and self.status not in (FAIL, ERROR)

    @property
    def doubts(self) -> list:
        """What looks odd about your data or settings, as sentences. The page starts with them."""
        return self.meta.get("doubts") or []

    @property
    def about(self) -> dict:
        """What you said about this run, such as the version of the model. You can add to it."""
        return self.meta.setdefault("about", {})

    def raise_if_failed(self, warnings: bool = False) -> Report:
        """Stop a pipeline when a check failed, or when nothing was judged.

        warnings: whether to stop at a warning too, of a check or about your data
        """
        serious = (FAIL, ERROR, WARN) if warnings else (FAIL, ERROR)
        why = [f"  {r.name}: {r.summary}" for r in self.results if r.status in serious]
        if why:
            why.insert(0, f"{len(why)} of {len(self.results)} checks did not pass:")
        if warnings and self.doubts:
            why += ["About your data:", *(f"  {text}" for text in self.doubts)]
        if why:
            raise ValidationFailed("\n".join(why))
        if not self.judged:
            raise ValidationFailed(f"Nothing was judged. {self.why_not_judged}")
        return self

    def __getitem__(self, name: str) -> CheckResult:
        """The result of a check, by the name that you gave it, its id or its title."""
        for part in ("key", "id", "name"):
            for r in self.results:
                if getattr(r, part) == name:
                    return r
        raise KeyError(f"No check {name!r}. Available: {[r.key for r in self.results]}")

    def __repr__(self) -> str:
        words = ONE if self.counts[WARN] == 1 else WORDS
        said = ", ".join(f"{n} {words[s]}" for s, n in self.counts.items() if n)
        said = said or self.why_not_judged
        width = max((len(r.name) for r in self.results), default=0)
        lines = [
            f"  {s:<5} {r.name:<{width}}  {r.summary}"
            for s in (FAIL, ERROR, WARN)
            for r in self.results
            if r.status == s
        ]
        task = [f"Predicts {predicts(self.meta)}"] if self.meta.get("task") else []
        weak = ", ".join(r.name for r in self.results if r.weak)
        few = [f"  Passed on too few rows to say much: {weak}"] if weak else []
        return "\n".join([f"{self.name}: {said}", *task, *lines, *few])

    # ---- exports ----

    def to_dict(self) -> dict:
        """The results as plain data, without charts and rows."""
        return as_data(self)

    def to_json(self, path=None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, allow_nan=False)
        if path is not None:
            save_text(text, path)
        return text

    def to_frame(self) -> pd.DataFrame:
        """One row per check, by the name that ``report[...]`` finds it with."""
        return pd.DataFrame(
            [
                {"check": r.key, "group": r.group, "status": r.status, "finding": r.summary}
                for r in self.results
            ]
        )

    def to_html(self, compact: bool = False) -> str:
        """The whole page. ``compact`` is the layout used inside notebooks."""
        return render(self._payload(compact))

    def save_html(self, path) -> str:
        """Write a self-contained page and return its absolute path."""
        return save_text(self.to_html(), path)

    def show(self, full: bool = False, height: int = 820):
        """Display in a notebook.

        ``full`` gives the browser layout, with the list of checks beside the result.
        """
        from IPython.display import HTML, display

        display(HTML(iframe(self.to_html(compact=not full), height)))

    def _repr_html_(self) -> str:
        return iframe(self.to_html(compact=True), 640)  # the page then sets its own height

    def _payload(self, compact: bool = False) -> dict:
        return one_run(self, compact)
