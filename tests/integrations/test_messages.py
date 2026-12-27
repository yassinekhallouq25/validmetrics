"""Slack and email. Nothing leaves this machine here."""

import json
from urllib.error import HTTPError

import pytest

from samples import frame01
from validmetrics import integrity_suite
from validmetrics.integrations import messages
from validmetrics.monitoring import Watched
from validmetrics.monitoring.alerts import Alert

HOOK = "https://hooks.example.com/secret"


@pytest.fixture
def result():
    report = integrity_suite().run(frame01(200))
    return Watched(report, [Alert("X", "Price < 0 & so", "bad", 5, 1, None)])


def test_slack(result, monkeypatch):
    sent = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    def urlopen(call, timeout):
        sent.append((call.full_url, json.loads(call.data)["text"]))
        return Answer()

    monkeypatch.setattr(messages.request, "urlopen", urlopen)
    assert messages.to_slack(result, HOOK, link="https://example.com/r")
    ((url, text),) = sent
    assert url == HOOK and "Price &lt; 0 &amp; so" in text and text.endswith("example.com/r")
    quiet = Watched(result.report)
    assert not messages.to_slack(quiet, HOOK) and len(sent) == 1
    assert messages.to_slack(quiet, HOOK, always=True) and len(sent) == 2
    with pytest.raises(ValueError, match="https"):
        messages.to_slack(result, "http://example.com")


def test_an_error_does_not_tell_the_secret_address(result, monkeypatch):
    def urlopen(call, timeout):
        raise HTTPError(call.full_url, 404, "no_service", {}, None)

    monkeypatch.setattr(messages.request, "urlopen", urlopen)
    with pytest.raises(ConnectionError) as e:
        messages.to_slack(result, HOOK)
    assert "secret" not in str(e.value) and "no_service" in str(e.value)


def test_email(result, monkeypatch):
    done = []

    class Server:
        def __init__(self, host, port, timeout):
            done.append(("connect", host, port))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def starttls(self, context):
            done.append("encrypt")

        def login(self, user, password):
            done.append(("login", user))

        def send_message(self, mail):
            done.append((mail["To"], mail["Subject"], mail.get_content()))

    monkeypatch.setattr(messages.smtplib, "SMTP", Server)
    settings = dict(sender="ml@example.com", host="mail.example.com", user="ml", password="x")
    assert messages.to_email(result, ["a@example.com", "b@example.com"], **settings)
    assert done[:3] == [("connect", "mail.example.com", 587), "encrypt", ("login", "ml")]
    to, subject, body = done[3]
    assert to == "a@example.com, b@example.com" and subject == "Data quality: 1 alert"
    assert "Price < 0 & so" in body
    assert not messages.to_email(Watched(result.report), "a@example.com", **settings)
