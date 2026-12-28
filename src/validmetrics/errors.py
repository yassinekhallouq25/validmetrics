"""Why a check did not run."""

from __future__ import annotations


class Unavailable(Exception):
    """Raised when a check cannot run on the given inputs. Shown as skipped."""


class NotApplicable(Unavailable):
    """The check is for another kind of problem. Left out of suite reports."""


def lacking(what: str, message: str) -> ValueError:
    """An error about something that a check needs and a broken batch doesn't give it: a "column",
    or the "answers" of the model. A monitor can tell then which other check explains it. Nothing
    explains an error without this, so that one is an alert of its own."""
    error = ValueError(message)
    error.lacks = what
    return error
