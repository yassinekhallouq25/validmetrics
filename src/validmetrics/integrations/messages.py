"""Send the alerts of a batch to people, by Slack or email.

Folder history tracks successful deliveries. Other stores send on state changes.
The text names columns and numbers, but never holds rows of your data.
"""

from __future__ import annotations

import hashlib
import json
import smtplib
import ssl
import warnings
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Union
from urllib import request
from urllib.error import URLError

from ..monitoring import Watched
from ..monitoring.alerts import is_watched
from ..report.history import Folder
from ..report.locks import alone

WAIT = 15  # seconds
AHEAD = timedelta(minutes=1)  # so much can the clocks of two computers differ
NEVER = datetime.min.replace(tzinfo=timezone.utc)


@contextmanager
def _delivery(result: Watched, destination: list, always: bool) -> Iterator[Optional[Watched]]:
    """What to tell a destination, or None when there is nothing new for it.

    A folder keeps a receipt for each one: the alerts that it knows of, and since which check. So a
    message that fails is sent again, nobody hears the same twice, and an alert is only said to be
    over where it was told. After a batch that came late, what counts is what is still open.
    """
    store = result._store
    if not isinstance(store, Folder):
        yield result if always or result.is_news else None
        return
    token = json.dumps([result.report.name, destination]).encode()
    name = ".delivery-" + hashlib.sha256(token).hexdigest()  # a webhook is a secret
    receipt = store.path / name
    with alone(store.path / (name + ".lock")):
        last, before = _told(receipt)
        checked, now = result.report.created, {k: [*v] for k, v in result.unresolved.items()}
        is_old = checked < last  # and says what was open at that time
        # Of a check that was taken out of the suite, nobody can say that it is fine again.
        over = [k for k in before if k not in now and is_watched(k, result._watched)]
        news = over or any(before.get(k) != since for k, since in now.items())
        if always or news and not is_old:
            alerts = [
                replace(a, is_new=a.key not in before or before[a.key] != now.get(a.key))
                for a in result.alerts
                if a.key in now or always
            ]
            yield replace(result, cleared=[before[k][0] for k in over], alerts=alerts)
        else:
            yield None
        if not is_old:  # and nothing failed, because that stops at yield
            part = store.path / (name + ".tmp")
            kept = {"checked": checked.isoformat(), "open": now}
            part.write_text(json.dumps(kept), encoding="utf8")
            part.replace(receipt)


def _told(receipt: Path) -> tuple:
    """(when that was checked which a destination heard of last, the alerts that it knows of).

    A receipt that can't be right counts as none, because to hear of an alert twice is better than
    never. When only its date can't be, nothing counts as older than that message. Or no alert would
    get through until that time has come.
    """
    try:
        kept = json.loads(receipt.read_text(encoding="utf8"))
        last = datetime.fromisoformat(kept["checked"]) if "checked" in kept else NEVER
        is_ahead = last - datetime.now(timezone.utc) > AHEAD
        if not _are_alerts(kept["open"]):
            return NEVER, {}
    except (OSError, KeyError, TypeError, ValueError):
        return NEVER, {}
    if is_ahead:
        about = f"The last message was about a check from {last:%d %b %Y %H:%M %Z}, which is still"
        warnings.warn(f"{about} to come. One of your clocks is wrong", stacklevel=5)
        last = NEVER
    return last, kept["open"]


def _are_alerts(known: Any) -> bool:
    """Whether this has the form {check: [its name, since when]}."""
    return isinstance(known, dict) and all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(text, str) for text in pair)
        for pair in known.values()
    )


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
