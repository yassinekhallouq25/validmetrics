"""What a check can ask for in ``requires``, and how to say that it isn't there."""

from __future__ import annotations

from typing import Sequence

from ..calc.kinds import CAT, DATE
from ..data import Context
from ..errors import NotApplicable, Unavailable
from ..snippets import source


def _name_a_date(c: Context) -> str:
    """Asks for the datetime column, with one that it could be."""
    found = [source(n) for n, kind in c.kinds.items() if kind == DATE]
    return "Needs a datetime column" + (f", such as datetime={found[0]}" if found else "")


_NEEDS = {
    "reference": (lambda c: c.reference is not None, "Needs a reference dataset"),
    "label": (lambda c: c.current.label is not None, "Needs a label column"),
    "reference_label": (
        lambda c: c.reference is not None and c.reference.label is not None,
        "Needs a reference dataset with a label column",
    ),
    "predictions": (lambda c: c.predictions.known(), "Needs a model or a prediction column"),
    "model": (lambda c: c.model is not None, "Needs the model object"),
    "datetime": (lambda c: c.current.datetime is not None, _name_a_date),
    "index": (lambda c: c.current.index is not None, "Needs an ID column (index=)"),
}
# Checks for a kind of data that isn't there are left out of suite reports altogether.
_KINDS = {
    "classification": (lambda c: c.task != "regression", "Only applies to classification"),
    "regression": (lambda c: c.task == "regression", "Only applies to regression"),
    "categorical": (lambda c: CAT in c.kinds.values(), "Needs a categorical feature"),
}


def look_for(requires: Sequence[str], ctx: Context):
    """Stop when the data lacks something that a check needs."""
    for need in sorted(requires, key=lambda n: n not in ("classification", "regression")):
        known, problem = (_KINDS, NotApplicable) if need in _KINDS else (_NEEDS, Unavailable)
        there, message = known[need]
        if not there(ctx):
            raise problem(message(ctx) if callable(message) else message)
