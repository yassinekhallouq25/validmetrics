"""Slack and email. Nothing leaves this machine here."""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
from urllib.error import HTTPError

import pytest

import validmetrics as vm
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


def test_folder_delivery_retries_and_deduplicates(tmp_path, monkeypatch):
    data = frame01(200)

    def batch(day):
        m = vm.Monitor(data, history=tmp_path, suite=vm.Suite("Volume", [vm.BatchSize()]))
        return m.check(data.iloc[:0], at=day)

    post = MagicMock(side_effect=[HTTPError(HOOK, 503, "unavailable", {}, None), MagicMock()])
    monkeypatch.setattr(messages.request, "urlopen", post)
    with pytest.raises(ConnectionError):
        messages.to_slack(batch("2025-01-01"), HOOK)
    assert messages.to_slack(batch("2025-01-02"), HOOK)
    assert not messages.to_slack(batch("2025-01-02"), HOOK)
    assert post.call_count == 2
    server = MagicMock()
    server.return_value.__enter__.return_value.send_message.side_effect = [OSError(), {}]
    monkeypatch.setattr(messages.smtplib, "SMTP", server)

    def email():
        return messages.to_email(batch("2025-01-01"), "you@example.com", "me@example.com", "smtp")

    with pytest.raises(OSError):
        email()
    assert email() and not email()


def test_recovery_only_reaches_destinations_that_received_opening(tmp_path, monkeypatch):
    data = frame01(200)
    monitor = vm.Monitor(data, history=tmp_path, suite=vm.Suite("Volume", [vm.BatchSize()]))
    incident = monitor.check(data.iloc[:0], at="2025-01-01")
    recovered = monitor.check(data, at="2025-01-02")
    post = MagicMock(side_effect=[OSError("offline"), MagicMock(), MagicMock()])
    monkeypatch.setattr(messages.request, "urlopen", post)
    with pytest.raises(OSError):
        messages.to_slack(incident, HOOK)
    assert messages.to_slack(incident, HOOK + "2")
    assert not messages.to_slack(recovered, HOOK)
    assert messages.to_slack(recovered, HOOK + "2")
    assert "Fine again" in json.loads(post.call_args.args[0].data)["text"]
    assert post.call_count == 3


def test_a_check_that_left_the_suite_is_not_said_to_be_fine(tmp_path, monkeypatch):
    data, sent = frame01(200), []

    def post(call, timeout):
        sent.append(json.loads(call.data)["text"])
        return MagicMock()

    monkeypatch.setattr(messages.request, "urlopen", post)

    def check(day, batch, *checks):
        suite = vm.Suite("Mine", [vm.BatchSize(), *checks])
        result = vm.Monitor(data, history=tmp_path, suite=suite).check(batch, at=day)
        messages.to_slack(result, HOOK)
        return result

    gaps = data.assign(a=float("nan"))
    for day in ("2026-01-01", "2026-01-02"):
        check(day, gaps, vm.MissingValues())
    assert len(sent) == 1 and "Missing values (2 failures" in sent[0]
    skipped = check("2026-01-03", data.iloc[:0], vm.MissingValues())  # an empty batch
    assert skipped.pending == ["Missing values"] and "Still unresolved: Missing values" in sent[1]
    later = [check(f"2026-01-0{n}", data) for n in (4, 5)]
    assert [r.pending for r in later] == [[], []]
    assert len(sent) == 3 and "Fine again: Batch size" in sent[2] and "Missing" not in sent[2]


class Kept:
    """Another place for texts than a folder."""

    def __init__(self):
        self.texts = []

    def write(self, name, text):
        self.texts.append((name, text))

    def read(self):
        yield from self.texts


def test_an_older_result_says_nothing_after_a_newer_one(tmp_path, monkeypatch):
    data, post = frame01(200), MagicMock()
    monkeypatch.setattr(messages.request, "urlopen", post)
    monitor = vm.Monitor(data, history=tmp_path, suite=vm.Suite("Volume", [vm.BatchSize()]))
    broken = monitor.check(data.iloc[:0], at="2026-01-01")
    fine = monitor.check(data, at="2026-01-02")
    assert not messages.to_slack(fine, HOOK) and not messages.to_slack(broken, HOOK)
    # What counts is when it was checked. A batch with a wrong date must not silence all others.
    monitor = vm.Monitor(data, history=tmp_path / "runs", suite=monitor.suite)
    assert messages.to_slack(monitor.check(data.iloc[:0], at="2262-01-01"), HOOK)
    assert messages.to_slack(monitor.check(data, at="2026-01-01"), HOOK)
    assert "Fine again" in json.loads(post.call_args.args[0].data)["text"]


def test_a_receipt_in_another_form_does_not_stop_a_message(tmp_path, monkeypatch):
    data, post = frame01(200), MagicMock()
    monkeypatch.setattr(messages.request, "urlopen", post)
    monitor = vm.Monitor(data, history=tmp_path, suite=vm.Suite("Volume", [vm.BatchSize()]))
    broken = monitor.check(data.iloc[:0], at="2026-01-01")
    assert messages.to_slack(broken, HOOK) and not messages.to_slack(broken, HOOK)
    (receipt,) = (p for p in tmp_path.glob(".delivery-*") if not p.suffix)
    known = json.loads(receipt.read_text())["open"]
    receipt.write_text(json.dumps({"at": "2026-01-01", "open": known}))  # as an older draft had it
    assert not messages.to_slack(broken, HOOK)
    for unreadable in ("", "{", "null", "[1]"):  # better twice than never
        receipt.write_text(unreadable)
        assert messages.to_slack(broken, HOOK) and not messages.to_slack(broken, HOOK)
    receipt.write_text(json.dumps({"at": "2026-01-01", "open": known}))
    assert messages.to_slack(monitor.check(data, at="2026-01-02"), HOOK)
    assert "Fine again" in json.loads(post.call_args.args[0].data)["text"]


@pytest.mark.parametrize(
    "receipt",
    [
        {"checked": None, "open": {}},
        {"checked": 5, "open": {}},
        {"checked": "bad", "open": {}},
        {"checked": "2026-01-01", "open": {}},  # in which time zone?
        {"checked": "2099-01-01T00:00:00+00:00", "open": {}},
        {"checked": "2026-01-01T00:00:00+00:00"},
        {"open": None},
        {"open": []},
        {"open": {"BatchSize": None}},
        {"open": {"BatchSize": []}},
        {"open": {"Another": [None, None]}},
        {"open": {"Another": "no"}},
    ],
    ids=str,
)
@pytest.mark.filterwarnings("ignore:The last message was about")
def test_a_receipt_that_can_not_be_right_is_none(tmp_path, monkeypatch, receipt):
    data, post = frame01(200), MagicMock()
    monkeypatch.setattr(messages.request, "urlopen", post)
    monitor = vm.Monitor(data, history=tmp_path, suite=vm.Suite("Volume", [vm.BatchSize()]))
    assert not messages.to_slack(monitor.check(data, at="2026-01-01"), HOOK)
    (path,) = (p for p in tmp_path.glob(".delivery-*") if not p.suffix)
    path.write_text(json.dumps(receipt))
    broken = monitor.check(data.iloc[:0], at="2026-01-02")
    assert messages.to_slack(broken, HOOK) and not messages.to_slack(broken, HOOK)
    assert post.call_count == 1
    assert messages.to_slack(monitor.check(data, at="2026-01-03"), HOOK)
    assert "Fine again" in json.loads(post.call_args.args[0].data)["text"]


@pytest.mark.parametrize("ahead", [timedelta(seconds=30), timedelta(hours=6), timedelta(days=9)])
def test_the_clock_of_another_computer_holds_no_alert_back(tmp_path, monkeypatch, ahead):
    """It told the channel of an open alert, and that this was hours from now."""
    data, post = frame01(200), MagicMock()
    monkeypatch.setattr(messages.request, "urlopen", post)
    suite = vm.Suite("Mine", [vm.BatchSize(), vm.MissingValues()])
    monitor = vm.Monitor(data, history=tmp_path, suite=suite, after=1)

    def last_said():
        return json.loads(post.call_args.args[0].data)["text"]

    empty = monitor.check(data.iloc[:0], at="2026-01-01")
    assert messages.to_slack(empty, HOOK)
    (receipt,) = (p for p in tmp_path.glob(".delivery-*") if not p.suffix)
    kept = json.loads(receipt.read_text())
    kept["checked"] = (datetime.now(timezone.utc) + ahead).isoformat()
    receipt.write_text(json.dumps(kept))
    gaps = monitor.check(data.assign(a=float("nan")), at="2026-01-02")
    if ahead < timedelta(minutes=1):  # so little that nothing tells which of them came first
        assert not messages.to_slack(gaps, HOOK)
        return
    with pytest.warns(UserWarning, match="One of your clocks is wrong"):
        assert messages.to_slack(gaps, HOOK)
    assert "- Missing values" in last_said() and "Fine again: Batch size" in last_said()
    # From now on the date is right again, so an older result has nothing to say.
    assert not messages.to_slack(gaps, HOOK) and not messages.to_slack(empty, HOOK)
    assert post.call_count == 2


@pytest.mark.parametrize("folder", [True, False])
def test_a_batch_that_comes_late_is_old_news(tmp_path, monkeypatch, folder):
    data, post = frame01(200), MagicMock()
    monkeypatch.setattr(messages.request, "urlopen", post)
    history = tmp_path if folder else vm.History(Kept())
    monitor = vm.Monitor(data, history=history, suite=vm.Suite("Volume", [vm.BatchSize()]))
    empty = data.iloc[:0]
    assert not messages.to_slack(monitor.check(data, at="2026-01-02"), HOOK)
    late = monitor.check(empty, at="2026-01-01")
    assert late.late and late.alerts and not late.unresolved and not late.is_news
    with pytest.raises(AssertionError, match="came late(.|\n)*The batch is empty"):
        late.raise_if_alert()  # the job for this batch still has to stop
    assert not messages.to_slack(late, HOOK)
    if folder:  # which knows that nobody heard of a problem, so there is none to be over
        assert not messages.to_slack(monitor.check(data, at="2026-01-02"), HOOK)
    assert not post.called
    assert messages.to_slack(late, HOOK, always=True) and post.called
    now = monitor.check(empty, at="2026-01-03")
    assert not now.late and messages.to_slack(now, HOOK)


def test_a_late_batch_can_tell_what_is_open_today(tmp_path, monkeypatch):
    """Two failures in a row are an alert, also when the first of them arrives last."""
    data, sent = frame01(200), []

    def post(call, timeout):
        sent.append(json.loads(call.data)["text"])
        return MagicMock()

    monkeypatch.setattr(messages.request, "urlopen", post)
    monitor = vm.Monitor(data, history=tmp_path, suite=vm.Suite("Gaps", [vm.MissingValues()]))
    gaps = data.assign(a=float("nan"))
    results = [monitor.check(gaps, at=f"2026-01-0{day}") for day in (3, 2)]
    assert [messages.to_slack(r, HOOK) for r in results] == [False, True]
    assert results[1].pending == ["Missing values"] and not results[1].alerts
    first, *_, last = sent[0].splitlines()
    assert first == "Gaps: nothing failed this time" and last == "Still unresolved: Missing values"
    assert not messages.to_slack(monitor.check(gaps, at="2026-01-04"), HOOK)  # known since then
    monitor.check(data, at="2026-01-05")
    assert messages.to_slack(monitor.check(data, at="2026-01-06"), HOOK)
    assert "Fine again: Missing values" in sent[1]
