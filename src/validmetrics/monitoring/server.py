"""Shows a dashboard in the browser. Python's own web server is enough for that."""

from __future__ import annotations

import base64
import errno
import hashlib
import ipaddress
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlsplit

from ..display.blocks import clean
from ..report.page import render_dashboard

HTML, JSON = "text/html; charset=utf-8", "application/json; charset=utf-8"


def serve(dashboard, host: str, port: int, refresh: float) -> None:
    """Answer until Ctrl+C."""
    with server(dashboard, host, port, refresh) as running:
        shown = f"[{host}]" if ":" in host else host
        at = f"http://{shown}:{running.server_address[1]}"
        print(f"The dashboard is at {at}. Press Ctrl+C to stop it.", flush=True)
        if not _is_own(host):
            print("Everybody who can reach this computer can read it, without a password.")
        try:
            running.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.")


def server(dashboard, host: str, port: int, refresh: float) -> ThreadingHTTPServer:
    """The server, which does not answer yet. Port 0 takes any that is free."""
    if not refresh >= 1:
        raise ValueError("refresh must be 1 second or more")
    kind = type("Handler", (_Handler,), dict(dashboard=dashboard, refresh=refresh, host=host))
    try:
        return _Server((host, port), kind)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        raise ValueError(f"Port {port} is in use already. Choose another one with port=") from None


class _Server(ThreadingHTTPServer):
    # On Windows, this would let two dashboards answer at the same address.
    allow_reuse_address = os.name != "nt"


class _Handler(BaseHTTPRequestHandler):
    """Answers with the page, its data, or the page over time of one model. It can only read."""

    dashboard = None
    refresh = 15.0
    host = ""
    server_version, sys_version = "validmetrics", ""

    def do_GET(self):
        if not self._is_for_us():
            return self._send(403, "text/plain; charset=utf-8", "This name is not mine.")
        asked = urlsplit(self.path)
        try:
            found = self._answer(asked.path, parse_qs(asked.query))
        except Exception as e:  # the page says so, and asks again later
            text = json.dumps({"error": f"{type(e).__name__}: {e}"})
            return self._send(500, JSON, text)
        if found is None:
            return self._send(404, "text/plain; charset=utf-8", "There is no such page.")
        return self._send(200, *found)

    def _answer(self, path: str, query: dict) -> Optional[tuple]:
        """(the kind of content, the content)"""
        if path == "/":
            return HTML, render_dashboard({**self.dashboard.state(), "refresh": self.refresh})
        if path == "/state":
            return JSON, json.dumps(clean(self.dashboard.state()), allow_nan=False)
        if path == "/trends":
            page = self.dashboard.trends(query.get("model", [""])[0])
            return None if page is None else (HTML, page)
        return None

    def _is_for_us(self) -> bool:
        """When only this computer may read the page, no web site may ask for it under a name of its
        own that leads here."""
        if not _is_own(self.host):
            return True
        name = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        return name is not None and _is_own(name)

    def _send(self, code: int, kind: str, text: str):
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", _policy(text if kind == HTML else ""))
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:  # the browser left
            pass

    def log_message(self, *_):
        """An open page asks all the time. That is no news."""


def _policy(page: str) -> str:
    """What a browser may do with a page: run the scripts that are in it, and ask here for more."""
    scripts = re.findall(r"<script>(.*?)</script>", page, flags=re.S)
    digests = (hashlib.sha256(code.encode("utf-8")).digest() for code in scripts)
    allowed = " ".join(f"'sha256-{base64.b64encode(d).decode()}'" for d in digests) or "'none'"
    return (
        f"default-src 'none'; script-src {allowed}; style-src 'unsafe-inline'; img-src data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )


def _is_own(host: str) -> bool:
    """Whether this name or address is that of the computer itself."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
