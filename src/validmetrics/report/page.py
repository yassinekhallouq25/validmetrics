"""One self-contained HTML page: no network, no external libraries."""

from __future__ import annotations

import html
import json
from importlib import resources
from pathlib import Path
from urllib.parse import quote

from ..core.status import WORDS
from ..display.blocks import clean
from .terms import used_in

# The parts of the page in ``assets/``, joined in this order.
STYLES = ("colors", "overview", "list", "widgets", "inside", "charts", "places")
SCRIPTS = (
    *("base", "plots", "help", "blocks", "matrix", "glances", "inside", "widgets"),
    *("filters", "gallery", "sheet", "overview", "list", "controls", "page"),
)


def _asset(name: str) -> str:
    return (resources.files(__package__) / "assets" / name).read_text(encoding="utf-8")


def _joined(kind: str, names: tuple) -> str:
    return "\n".join(_asset(f"{kind}/{name}.{kind}") for name in names)


def render(payload: dict) -> str:
    """The page for what ``Report`` or ``History`` has to show."""

    def as_json(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    payload = clean(payload)
    data = as_json({**payload, "terms": used_in(as_json(payload))})
    # "<" can only occur inside JSON strings, where the escape is equivalent.
    for char, escape in (("<", "\\u003c"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        data = data.replace(char, escape)
    page = _asset("report.html")
    parts = {
        "{{title}}": html.escape(payload["title"]),
        "{{icon}}": quote(_asset("icon.svg")),
        "{{css}}": _joined("css", STYLES),
        "{{js}}": _joined("js", SCRIPTS),
        "{{fallback}}": _fallback(payload),
        "{{data}}": data,  # goes last, so its content is never searched for placeholders
    }
    for key, value in parts.items():
        page = page.replace(key, value, 1)
    return page


def _fallback(payload: dict) -> str:
    """What the page shows without scripts."""

    def row(cells, tag="td"):
        return "<tr>" + "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in cells) + "</tr>"

    def conditions(c):
        return "; ".join(f"{g['label']}: {', '.join(g['limits'])}" for g in c["gauges"])

    rows = [
        row([c["name"], WORDS[c["status"]], c["summary"], conditions(c)]) for c in payload["checks"]
    ]
    head = row(["Check", "Result", "Finding", "Conditions"], "th")
    return f"<table>{head}{''.join(rows)}</table>"


# Jupyter takes the frame out of a notebook that was run elsewhere, and leaves the text inside it.
HIDDEN = "This report stays hidden until you run the notebook yourself, or trust it."


def iframe(page: str, height: int) -> str:
    """Isolate the report from the notebook's own styles and scripts."""
    style = f"width:100%;height:{height}px;border:0;border-radius:10px"
    source = html.escape(page, quote=True)
    return (
        f'<iframe srcdoc="{source}" title="validmetrics report" style="{style}">{HIDDEN}</iframe>'
    )


def save_page(page: str, path) -> str:
    """Write a page and return its absolute path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(page, encoding="utf-8")
    return str(p.resolve())
