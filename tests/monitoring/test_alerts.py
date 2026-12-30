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


def levels(*values, limit=1.3, reference=1.0, metric="rmse", noise=0.0):
    """One run for each value: beyond the limit it only warns, and at or above 100 it fails."""
    every = []
    for i, v in enumerate(values, 1):
        soft = limit < v < 100
        status = F if v >= 100 else W if soft else P
        condition = dict(metric=metric, label="RMSE", value=v, low=None, high=limit, fmt="num")
        condition.update(severity=W if soft else F, softened="a guess" if soft else "")
        check = dict(key="quality", name="quality", summary="Bad.", status=status, weight=5)
        check.update(certain=False, original_status=F if soft else "", conditions=[condition])
        check["metrics"] = {metric: v, f"reference_{metric}": reference, f"noise.{metric}": noise}
        every.append({"at": f"2026-01-{i:02}T00:00:00+00:00", "checks": [check]})
    return every


def story(history, **settings):
    """For each run: ! for an alert, + when it is over, and . otherwise."""
    each = [history[: n + 1] for n in range(len(history))]
    return "".join(
        "!" if active(h, **settings) else "+" if cleared(h, **settings) else "." for h in each
    )


@pytest.mark.parametrize(
    "values, told",
    [
        ([2, 3, 4, 5], "..!!"),  # the first batch is how it is, and all others are worse
        ([3, 3.1, 2.9, 3, 3.2, 3.1], "......"),  # as bad as from the start
        ([2, 2.2, 2.4, 2.6, 2.8, 3, 3.2, 3.4], "......!!"),  # step by step
        ([1, 1.1, 1, 1.6, 1.7], "....!"),  # it was fine at the start
        ([0.1, 0.1, 0.1, 1.31, 1.32], "....!"),  # new rows were no problem before
        ([0.1, 0.1, 0.1, 1.2, 1.3], "....."),  # worse than that, and still fine
        ([2, 9, 2, 9, 2], "....."),  # never twice in a row
        ([150, 151, 10, 11, 12, 11], ".!...."),  # nobody knows how it was before
        ([2, 150, 151, 10, 11, 12], "..!!!!"),  # that is worse than before
        ([10, 150, 151, 10, 11, 12], "..!.+."),  # back to how it was
        ([2, 3, 4, 2, 2], "..!.+"),
        ([150, 151, 10, 1, 1], ".!..+"),  # below the limit, it is fine in any case
        ([150, 151, 1, 10, 1], ".!..."),  # fine twice, and not in a row
        ([150, 151, 1, 10, 1, 1], ".!...+"),
        ([150, 151, 1, 10, 10, 1, 10, 1, 1], ".!......+"),
        ([150, 10, 150, 10], "...."),
    ],
)
def test_a_failure_that_only_warns(values, told):
    """It is an alert when it gets worse, and ends none unless it is back to how it was."""
    assert story(levels(*values)) == told


def test_a_skipped_check_does_not_interrupt_its_recovery():
    history = levels(150, 151, 1, 0, 1)
    history[3]["checks"][0].update(status="skip", original_status="", conditions=[], metrics={})
    assert story(history) == ".!..+"


def test_every_failure_that_only_warns_starts_the_recovery_again():
    assert story(levels(150, 10, 1), after=1) == "!.+"
    assert story(levels(150, 151, 152, 1, 1, 10, 1, 1, 1), after=3) == "..!.....+"


def test_what_got_worse_is_told():
    (alert,) = active(levels(2, 3, 4))
    assert alert.runs == 2 and alert.since.day == 2 and alert.is_new
    assert alert.summary.startswith("Bad. It got worse since the first batches")
    assert "RMSE was 2, and is 4 now" in alert.summary


def test_a_decline_is_more_than_chance():
    assert story(levels(2, 3, 3, 3)) == "..!!"
    assert story(levels(2, 3, 3, 3, noise=0.5)) == "...."


def test_another_reference_starts_again():
    before, after = levels(2, 2, 2), levels(9, 9, 9, 9, 9, reference=5.0, limit=6.5)[3:]
    assert story([*before, *after]) == "....."
    assert story([*before, *levels(9, 9, 9, 9, 9)[3:]]) == "....!"


@pytest.mark.parametrize("escalate, told", [(None, "....."), (1, "!!!!!"), (3, "..!!!")])
def test_failures_that_only_warn_can_count_after_a_while(escalate, told):
    history = levels(3, 3, 3, 3, 3)
    assert story(history, escalate=escalate) == told
    if escalate == 3:
        (alert,) = active(history[:3], escalate=3)
        assert alert.runs == 3 and alert.since.day == 1 and "3 batches in a row" in alert.summary
        assert story(levels(3, 3, 1, 3, 3, 1), escalate=3) == "......"
        assert story(levels(3, 3, 3, 1, 1), escalate=3) == "..!.+"


def test_runs_from_an_older_version_have_no_levels():
    history = runs(quality=[W, W, W])
    for run in history:
        run["checks"][0]["original_status"] = F
    assert story(history) == "..."
