"""One self-contained HTML page: no network, no external libraries."""

from __future__ import annotations

import html
import json
import re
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
    payload = clean(payload)
    data = _as_json({**payload, "terms": used_in(_as_json(payload))})
    return _filled(payload["title"], STYLES, SCRIPTS, _fallback(payload), data)


def _as_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _filled(title: str, styles: tuple, scripts: tuple, fallback: str, data: str) -> str:
    """The page made of these parts. ``fallback`` is HTML, and ``data`` JSON."""
    # "<" can only occur inside JSON strings, where the escape is equivalent.
    for char, escape in (("<", "\\u003c"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        data = data.replace(char, escape)
    parts = {
        "title": html.escape(title),
        "icon": quote(_asset("icon.svg")),
        "css": _joined("css", styles),
        "js": _joined("js", scripts),
        "fallback": fallback,
        "data": data,
    }
    # All at once, because your data can hold a text such as "{{data}}" too.
    return re.sub(r"\{\{(\w+)\}\}", lambda place: parts[place[1]], _asset("report.html"))


DASHBOARD = ("colors", "charts", "dashboard"), ("base", "dashboard")


def render_dashboard(state: dict) -> str:
    """The page for what ``Dashboard`` knows about all models."""
    said = [f"{m['name']}: {m['said']}. {m['late']}".strip() for m in state["models"]]
    fallback = "".join(f"<p>{html.escape(line)}</p>" for line in said)
    data = clean({**state, "names": ["Batch", "Reference"]})
    return _filled(state["title"], *DASHBOARD, fallback, _as_json(data))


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


def save_text(text: str, path) -> str:
    """Write a page or the results, make the folder for it, and return the absolute path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p.resolve())
