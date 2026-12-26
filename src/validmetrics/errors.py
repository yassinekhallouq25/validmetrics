"""Why a check did not run."""


class Unavailable(Exception):
    """Raised when a check cannot run on the given inputs. Shown as skipped."""


class NotApplicable(Unavailable):
    """The check is for another kind of problem. Left out of suite reports."""
