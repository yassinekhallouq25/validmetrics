"""Send the alerts of a batch to people, by Slack or email.

Nothing is sent when nothing changed since the batch before, so that a message always means
something. The text names columns and numbers, but never holds rows of your data.
"""

from __future__ import annotations

import json
import smtplib
import ssl
from email.message import EmailMessage
from typing import Optional, Sequence, Union
from urllib import request
from urllib.error import URLError

from ..monitoring import Watched

WAIT = 15  # seconds


def to_slack(result: Watched, webhook: str, link: str = "", always: bool = False) -> bool:
    """Post the alerts to a channel. Returns whether there was something to say.

    webhook: the address that Slack gives you for an incoming webhook. It is a secret: whoever has
             it can post, so read it from the environment and keep it out of your code
    link:    where people can open the report
    always:  also post when nothing changed
    """
    if not (always or result.is_news):
        return False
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
    if not (always or result.is_news):
        return False
    text = result.message(link)
    mail = EmailMessage()
    mail["Subject"] = " ".join(text.partition("\n")[0].split())
    mail["From"], mail["To"] = sender, to if isinstance(to, str) else ", ".join(to)
    mail.set_content(text)
    with smtplib.SMTP(host, port, timeout=WAIT) as server:
        server.starttls(context=ssl.create_default_context())
        if user:
            server.login(user, password or "")
        server.send_message(mail)
    return True
