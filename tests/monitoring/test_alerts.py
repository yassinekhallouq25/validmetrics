"""When a failure becomes an alert."""

from validmetrics.monitoring.alerts import active, cleared

F, W, P, S, E = "fail", "warn", "pass", "skip", "error"


def runs(**checks):
    """One run for each status. A name that starts with ``sure`` can't fail by chance."""
    every = []
    for i in range(max(map(len, checks.values()))):
        found = [
            dict(key=k, name=k, summary="", status=v[i], weight=5, certain=k.startswith("sure"))
            for k, v in checks.items()
        ]
        every.append({"at": f"2026-01-{i + 1:02}T00:00:00+00:00", "checks": found})
    return every


def names(history, after=2):
    return [a.key for a in active(history, after)]


def test_most_alerts_wait():
    assert names(runs(drift=[P, F])) == []
    assert names(runs(drift=[P, F]), after=1) == ["drift"]
    assert names(runs(drift=[F, P, F])) == []
    assert names(runs(drift=[F, W, F])) == []
    assert names(runs(drift=[F, F])) == ["drift"]
    assert names(runs(sure_size=[P, F])) == ["sure_size"]
    assert names([]) == []


def test_a_check_without_a_verdict_neither_counts_nor_ends_a_streak():
    (alert,) = active(runs(quality=[F, S, S, F]))
    assert alert.runs == 2 and alert.since.day == 1 and alert.is_new
    assert names(runs(quality=[F, F, S])) == []


def test_an_alert_is_new_once():
    three = runs(drift=[F, F, F])
    assert [active(three[:n])[0].is_new for n in (2, 3)] == [True, False]
    assert "3 times in a row, since 01 Jan 2026" in str(active(three)[0])


def test_what_is_fine_again():
    assert cleared(runs(drift=[F, F, P])) == ["drift"]
    assert cleared(runs(drift=[F, F, W])) == ["drift"]
    assert cleared(runs(drift=[F, F, S])) == []  # nobody knows
    assert cleared(runs(drift=[P, F, P])) == []  # there was no alert
    assert cleared([]) == []


def test_a_crash_is_an_alert_unless_the_batch_explains_it():
    assert names(runs(importance=[P, E])) == ["importance"]
    assert names(runs(importance=[P, E], sure_schema=[P, F])) == ["sure_schema"]
