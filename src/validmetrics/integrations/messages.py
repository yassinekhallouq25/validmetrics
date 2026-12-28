"""Send the alerts of a batch to people, by Slack or email.

Folder history tracks successful deliveries. Other stores send on state changes.
The text names columns and numbers, but never holds rows of your data.
"""

from __future__ import annotations

import hashlib
import json
import smtplib
import ssl
from contextlib import contextmanager
from dataclasses import replace
from email.message import EmailMessage
from typing import Optional, Sequence, Union
from urllib import request
from urllib.error import URLError

from ..monitoring import Watched
from ..report.history import Folder
from ..report.locks import alone

WAIT = 15  # seconds


@contextmanager
def _delivery(result, destination, always):
    """Keep the last successfully sent incident state per suite and destination."""
    store = result._store
    if not isinstance(store, Folder):
        yield result if always or result.is_news else None
        return
    token = json.dumps([result.report.name, destination]).encode()
    name = ".delivery-" + hashlib.sha256(token).hexdigest()
    receipt = store.path / name
    with alone(store.path / (name + ".lock")):
        previous = json.loads(receipt.read_text(encoding="utf8")) if receipt.exists() else None
        current = {key: list(value) for key, value in result.unresolved.items()}
        if (
            not always
            and previous is not None
            and (result._at < previous["at"] or current == previous["open"])
        ):
            yield None
            return
        if not always and previous is None and not current:
            yield None
            return
        # A destination can miss an opening or a recovery. Report only changes
        # relative to the incidents that this destination actually received.
        delivered = previous["open"] if previous else {}
        closed = [v[0] for k, v in delivered.items() if k not in current]
        alerts = [
            replace(a, is_new=delivered.get(a.key) != current.get(a.key)) for a in result.alerts
        ]
        yield replace(result, cleared=closed, alerts=alerts)
        # A failed send raises at yield and leaves the previous receipt untouched.
        if previous is None or result._at >= previous["at"]:
            pending = store.path / (name + ".tmp")
            pending.write_text(json.dumps({"at": result._at, "open": current}), encoding="utf8")
            pending.replace(receipt)


def to_slack(result: Watched, webhook: str, link: str = "", always: bool = False) -> bool:
    """Post the alerts to a channel. Returns whether there was something to say.

    webhook: the address that Slack gives you for an incoming webhook. It is a secret: whoever has
             it can post, so read it from the environment and keep it out of your code
    link:    where people can open the report
    always:  also post when nothing changed
    """
    with _delivery(result, ["slack", webhook], always) as send:
        if not send:
            return False
        return _post(send, webhook, link)


def _post(result, webhook, link):
    if not webhook.startswith("https://"):
        raise ValueError("webhook must be an address that starts with https://")
    text = result.message(link)
    for sign, code in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;")):
        text = text.replace(sign, code)
    body = json.dumps({"text": text}).encode("utf-8")
    call = request.Request(webhook, body, {"Content-Type": "application/json"})
    try:
        with request.urlopen(call, timeout=WAIT):
            return True
    except URLError as e:  # without the address, which must not end up in a log
        raise ConnectionError(f"Slack did not take the message: {e.reason}") from None


def to_email(
    result: Watched,
    to: Union[str, Sequence[str]],
    sender: str,
    host: str,
    port: int = 587,
    user: Optional[str] = None,
    password: Optional[str] = None,
    link: str = "",
    always: bool = False,
) -> bool:
    """Mail the alerts, over an encrypted connection. Returns whether there was something to say.

    host, port, user, password: of your mail server. Read the password from the environment
    link, always: as in ``to_slack``
    """
    recipients = [to] if isinstance(to, str) else sorted(to)
    with _delivery(result, ["email", host, port, sender, recipients], always) as send:
        if not send:
            return False
        return _mail(send, to, sender, host, port, user, password, link)


def _mail(result, to, sender, host, port, user, password, link):
    text = result.message(link)
    mail = EmailMessage()
    mail["Subject"] = " ".join(text.partition("\n")[0].split())
    mail["From"], mail["To"] = sender, to if isinstance(to, str) else ", ".join(to)
    mail.set_content(text)
    with smtplib.SMTP(host, port, timeout=WAIT) as server:
        server.starttls(context=ssl.create_default_context())
        if user:
            server.login(user, password or "")
        if server.send_message(mail):
            raise ConnectionError("Mail server refused some recipients")
    return True
