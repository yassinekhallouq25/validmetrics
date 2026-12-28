"""When a failure becomes an alert."""

import pytest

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
    assert "2 failures since" in str(alert)
    assert alert.runs == 2 and alert.since.day == 1 and alert.is_new
    assert names(runs(quality=[F, F, S])) == []


def test_an_alert_is_new_once():
    three = runs(drift=[F, F, F])
    assert [active(three[:n])[0].is_new for n in (2, 3)] == [True, False]
    assert "3 failures since 01 Jan 2026" in str(active(three)[0])


def test_an_alert_is_over_when_the_check_is_fine_twice():
    assert cleared(runs(drift=[F, F, P])) == []
    assert cleared(runs(drift=[F, F, P, P])) == ["drift"]
    assert cleared(runs(drift=[F, F, P, W])) == ["drift"]
    assert cleared(runs(drift=[F, F, P, P, P])) == []  # said once
    assert cleared(runs(drift=[F, F, P, S])) == []  # nobody knows
    assert cleared(runs(drift=[F, F, P, S, P])) == ["drift"]
    assert cleared(runs(drift=[P, F, P, P])) == []  # there was no alert
    assert cleared(runs(sure_size=[F, P])) == ["sure_size"]  # it came at once, and goes at once
    assert cleared([]) == []


def test_a_value_close_to_its_limit_is_no_news_every_week():
    history = runs(quality=[F, F, P, F, P, F])
    assert names(history[:3]) == []  # it is fine now, so nobody has to look
    (alert,) = active(history)
    assert not alert.is_new and alert.runs == 4 and alert.since.day == 1


def test_a_crash_is_an_alert_unless_the_batch_explains_it():
    assert names(runs(importance=[P, E])) == ["importance"]
    both = runs(importance=[P, E], sure_schema=[P, F])
    assert names(both) == ["importance", "sure_schema"]
    importance, schema = both[-1]["checks"]
    importance["lacks"], schema["id"] = "answers", "SchemaMatch"
    assert names(both) == ["sure_schema"]


@pytest.mark.parametrize(
    "lacks, broken, hidden",
    [
        ("answers", "SchemaMatch", True),
        ("answers", "NewCategories", True),
        ("answers", "NewCategories.by.region", True),
        ("answers", "DuplicateRows", False),  # no model fails because of those
        ("column", "SchemaMatch", True),
        ("column", "NewCategories", False),
        ("", "SchemaMatch", False),  # the check itself went wrong
        (None, "SchemaMatch", False),  # nobody knows
    ],
)
def test_only_what_a_broken_batch_explains_is_left_out(lacks, broken, hidden):
    (run,) = runs(quality=[E], sure_data=[F])
    quality, data = run["checks"]
    quality["lacks"], data["id"] = lacks, broken
    assert names([run]) == (["sure_data"] if hidden else ["quality", "sure_data"])
