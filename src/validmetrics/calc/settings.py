"""The settings of a model in words that are safe to show: no password, no key and no data."""

from __future__ import annotations

import re
from numbers import Number
from typing import Any

HIDDEN = "(hidden)"
MOST = 120  # characters
# Parts of a name, in any way to write it: apiKey, API_KEY and api-key are all "api key".
_SECRET = re.compile(
    r"pass(word|wd|phrase|code)?|pwd|secrets?|credentials?|creds?|auth|authorization|bearer|"
    r"cookies?|jwt|dsn|apikey|accesskey|secretkey|privatekey|signature|sas"
)
_KEY_OF = re.compile(
    r"\b(api|access|private|secret|account|encryption|signing|subscription|license|service|master|"
    r"shared|ssh|client|app|auth) ?keys?\b|\b(connection|conn) ?(string|str|url|uri)\b"
)
_TOKEN = re.compile(r"\btokens?\b")
_KEEP = {"token pattern"}  # a pattern for words, in scikit-learn
# Values that give themselves away, whatever they are called.
_LOOKS_SECRET = re.compile(
    r"://[^/\s:@]*:[^/\s@]+@"  # a password in an address
    r"|[?&;](sig|key|token|password|pwd|api_?key|access_?token|AccountKey)="
    r"|\b(password|pwd|secret|api_?key|access_?key|account_?key|token)\s*[=:]\s*\S"
    r"|\b(bearer|basic)\s+[\w+/=.~-]{8,}"
    r"|-----BEGIN"
    r"|\beyJ[\w-]{8,}\.[\w-]+"  # a JSON web token
    r"|\b(sk|pk|rk|ghp|gho|ghs|ghu|github_pat|glpat|hf|xox[a-z])[-_][\w-]{10,}"
    r"|\b(AKIA|ASIA)[A-Z0-9]{12,}|\bAIza[\w-]{20,}",
    re.I,
)


def is_secret(name: Any) -> bool:
    """Whether a setting with this name holds something like a password."""
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    words = re.sub(r"[\W_]+", " ", words).strip().lower()
    if words in _KEEP:
        return False
    found = any(_SECRET.fullmatch(w) for w in words.split()) or _KEY_OF.search(words)
    return bool(found or _TOKEN.search(words))


def described(name: Any, value: Any) -> str:
    """The value of a setting in a few words.

    Numbers, texts and lists of them are written out. Of anything else only the type is told,
    because nobody knows what its text holds: another model has settings of its own, and a table has
    rows.
    """
    text = _described(name, value, 0)
    return text if len(text) <= MOST else text[: MOST - 3] + "..."


def _described(name: Any, v: Any, depth: int) -> str:
    if v is None or isinstance(v, bool):
        return repr(v)
    if is_secret(name) and not (_TOKEN.search(str(name).replace("_", " ")) and _is_number(v)):
        return HIDDEN  # but max_tokens=100 is no secret
    if _is_number(v):
        return repr(v)
    if isinstance(v, str):
        return HIDDEN if _LOOKS_SECRET.search(v) else repr(str(v))
    if isinstance(v, (dict, list, tuple, set, frozenset)):
        return _of_many(v, depth)
    if isinstance(v, type) or callable(v) and hasattr(v, "__qualname__"):
        return str(getattr(v, "__qualname__", ""))
    shape = getattr(v, "shape", None)
    size = f" of shape {shape}" if isinstance(shape, tuple) else ""
    return f"{type(v).__name__}{size}" if size else f"{type(v).__name__}(...)"


def _is_number(v: Any) -> bool:
    return isinstance(v, Number) or type(v).__module__ == "numpy" and getattr(v, "shape", 0) == ()


def _of_many(v: Any, depth: int) -> str:
    """What is in a dict, a list and the like, up to three levels deep."""
    if depth >= 3 and v:
        return f"{type(v).__name__} of {len(v)}"
    if isinstance(v, dict):
        parts = [f"{_described('', k, 3)}: {_described(k, x, depth + 1)}" for k, x in v.items()]
        return "{" + ", ".join(parts) + "}"
    parts, items = [], list(v)
    # A pair such as ("api_key", "abc") says by its first part what the second one is.
    named = isinstance(v, tuple) and len(items) > 1 and isinstance(items[0], str)
    for i, x in enumerate(items):
        parts.append(_described(items[0] if named and i else "", x, depth + 1))
    start, end = {tuple: "()", list: "[]"}.get(type(v), "{}")
    return f"{start}{', '.join(parts)}{',' if start == '(' and len(parts) == 1 else ''}{end}"
