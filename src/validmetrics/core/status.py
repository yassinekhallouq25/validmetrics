"""How a check can end."""

FAIL, WARN, PASS, INFO, SKIP, ERROR = "fail", "warn", "pass", "info", "skip", "error"
NOT_APPLICABLE = "n/a"  # left out of suite reports

ORDER = (FAIL, ERROR, WARN, PASS, INFO, SKIP)  # the most serious first
WORDS = {
    FAIL: "failed",
    ERROR: "could not run",
    WARN: "need a look",
    PASS: "passed",
    INFO: "for information",
    SKIP: "skipped",
}
ONE = {**WORDS, WARN: "needs a look"}  # the same for a single check
