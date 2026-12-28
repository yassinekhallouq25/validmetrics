"""A pass means that something was checked."""

import copy

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, frame01, pair01


def test_nothing_judged_is_no_pass():
    cur, _ = pair01()
    skipped = vm.drift_suite().run(cur)
    assert skipped.judged == 0 and not skipped.passed
    with pytest.raises(vm.ValidationFailed, match="All 12 checks were skipped .*needs a ref"):
        skipped.raise_if_failed()
    free = vm.Suite("Look", [vm.ColumnProfile(), vm.LabelDrift()]).run(cur)
    with pytest.raises(vm.ValidationFailed, match="1 check has no limit, and 1 was skipped"):
        free.raise_if_failed()
    assert vm.integrity_suite().run(cur).raise_if_failed().judged > 10


def test_a_check_you_require_has_to_give_a_verdict():
    df = frame01().assign(p=lambda d: d["y"])
    suite = vm.performance_suite()
    assert suite.run(ds(df, prediction="p")).passed  # although much was skipped
    suite.require("BaselineComparison", vm.ClassificationQuality)
    rep = suite.run(ds(df, prediction="p"))
    skipped, free = rep["BaselineComparison"], rep["ClassificationQuality"]
    assert not rep.passed and skipped.status == free.status == "fail"
    assert "You require this check, and it was skipped: Needs a reference" in skipped.summary
    assert "there is no limit" in free.summary and ".expect(" in free.accept
    suite["ClassificationQuality"].expect("f1", vm.gte(0.9))
    assert suite.run(ds(df, prediction="p"))["ClassificationQuality"].status == "pass"
    wrong_task = vm.RegressionQuality().require().run(ds(df, prediction="p"))
    assert wrong_task.status == "fail" and "Only applies to regression" in wrong_task.summary
    with pytest.raises(KeyError, match="No check 'Typo'"):
        suite.require("Typo")
    twice = vm.Suite("Two", [vm.LabelDrift(), vm.LabelDrift("psi")]).require("LabelDrift")
    assert [r.status for r in twice.run(ds(df)).results] == ["fail", "fail"]


def test_checks_are_skipped_when_there_is_nothing_to_check():
    df = frame(200)
    bare = ds(df, features=[])
    for check in (vm.ConflictingLabels, vm.RowOverlap, vm.PowerChange):
        assert check().run(bare, bare).status == "skip", check
    assert vm.DuplicateRows().run(vm.Dataset(df, features=[])).status == "skip"

    roles = dict(prediction="p", features=["a"], task="classification")
    unlabelled = ds(df.assign(y=None, p="yes"), **roles)
    assert vm.ClassBalance().run(unlabelled).status == "skip"
    labelled = ds(df.assign(p=df["y"]), **roles)
    assert vm.BaselineComparison().run(labelled, unlabelled).status == "skip"


def test_a_limit_of_yours_that_cannot_be_tested():
    data = ds(frame().assign(p=lambda d: d["y"]), prediction="p")
    check = vm.ClassificationQuality().expect("f1", vm.gte(0.9)).expect("roc_auc", vm.gte(0.9))
    res = check.run(data)
    assert res.status == "warn" and [c.status for c in res.conditions] == ["pass", "skip"]
    why = "because there are no probabilities"
    assert f"Your limit on ROC AUC could not be tested, {why}." in res.summary
    gauge = res._as_report()._payload()["checks"][0]["gauges"][1]
    assert gauge["status"] == "skip" and gauge["limit"] == f"Fails below 0.900. Not tested, {why}"
    strict = vm.Suite("Gate", [check.require()]).run(data)
    with pytest.raises(vm.ValidationFailed, match="ROC AUC could not be tested"):
        strict.raise_if_failed()
    old = vm.ClassificationQuality().expect("f1", vm.near_reference(0.1)).run(data)
    assert old.status == "warn" and "the reference has no value for it" in old.summary
    # The limits that a check has by itself only hold where they can.
    assert vm.ClassificationQuality().run(data).status == "info"


def full_table(n, seed):
    """One column of each kind, and one for each role."""
    rng, words = np.random.default_rng(seed), ["good", "late", "box", "team", "very", "ship"]
    df = pd.DataFrame({"num": rng.normal(size=n), "other": rng.normal(size=n)})
    df["cat"] = rng.choice(list("xyz"), n)
    df["text"] = [" ".join(rng.choice(words, 12)) for _ in range(n)]
    df["when"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 9000, n), unit="h")
    df["id"] = rng.permutation(10**6)[:n]
    df["y"] = np.where(df["num"] + rng.normal(0, 0.5, n) > 0, "yes", "no")
    df["p"] = np.where(df["num"] > 0, "yes", "no")
    return df


COLUMNS = {
    "features": ["num", "other", "cat", "text"],
    "strings": ["cat", "text", "y"],
    "label": ["y"],
    "dates": ["when"],
    "ids": ["id"],
}
ON_STRINGS = {"MixedTypes", "SpellingVariants", "JunkText", "BrokenText", "StringLengths"}
ON_ROWS = {"DuplicateRows", "DuplicateColumns", "UnusualRows", "CorrelatedFeatures"}
WITH_LABEL = {"ConflictingLabels", "LabelLeakage", "PowerChange"}
ON_BOTH = {"FeatureDrift", "NewCategories", "OutOfRange", "CorrelationChange", "RowOverlap"}
LABELS = {"LabelDrift", "NewLabels", "PowerChange"}
SCORES = {"ClassificationQuality", "BaselineComparison", "QualityOverTime", "WeakSegments"}
NOTHING_THERE = {  # (what is empty, on which side): the checks that need it
    ("features", "current"): {*ON_ROWS, *WITH_LABEL, *ON_BOTH, "WeakSegments"},
    ("features", "reference"): {*ON_BOTH, "PowerChange"},
    ("strings", "current"): ON_STRINGS,
    ("label", "current"): {
        *WITH_LABEL,
        *LABELS,
        *SCORES,
        "ClassBalance",
        "IdentifierLeakage",
        "UnlabelledSegments",
    },
    ("label", "reference"): LABELS,
    ("dates", "current"): {"DateOverlap", "QualityOverTime"},
    ("dates", "reference"): {"DateOverlap"},
    ("ids", "current"): {"IndexOverlap"},
    ("ids", "reference"): {"IndexOverlap"},
}


@pytest.mark.parametrize("what,side", NOTHING_THERE)
def test_no_check_passes_without_anything_to_check(what, side):
    sides = {"current": full_table(400, 1), "reference": full_table(400, 2)}
    sides[side][COLUMNS[what]] = np.nan
    roles = dict(prediction="p", datetime="when", index="id")
    rep = vm.full_suite().run(*(ds(df, **roles) for df in sides.values()))
    assert rep.counts["error"] == 0, rep
    passed = {r.id for r in rep.results if r.status in ("pass", "info")}
    assert not passed & NOTHING_THERE[what, side]


@pytest.mark.parametrize("gone", [["p", "y"], [*COLUMNS["features"], "when"]], ids=" ".join)
def test_a_reference_that_cannot_be_used_hides_no_failure(gone):
    """What the current data do wrong by themselves, they still do wrong next to it."""
    now, old = (
        full_table(400, seed).assign(y2=lambda d: d["y"].map(lambda v: [v]), p2=[["no"]] * 400)
        for seed in (1, 2)
    )
    old[[*gone, *(f"{c}2" for c in gone if c in "yp")]] = np.nan
    roles = dict(prediction="p", datetime="when", index="id", features=COLUMNS["features"])
    now, old = ds(now, **roles), ds(old, task="classification", **roles)
    others = [vm.GroupFairness("cat"), vm.MultilabelQuality("y2", "p2"), vm.BatchSize()]
    for check in [*vm.full_suite().checks, *others]:
        if "reference" in check.requires:
            continue
        found = check.run(now).metrics
        own = [m for m, v in found.items() if isinstance(v, (int, float)) and "." not in m]
        strict = copy.copy(check).without_defaults()
        for metric in own:
            strict.expect(metric, vm.gt(1e12))
        judged = [c.status for c in strict.run(now, old).conditions]
        assert judged == ["fail"] * len(own), check.id


def test_a_result_tells_what_was_left_out():
    cur, ref = frame(seed=1).assign(b=np.nan), frame(seed=2)
    res = vm.FeatureDrift().run(ds(cur, name="May"), ds(ref))
    assert res.status == "pass" and res.left_out == {"b": "no values in May"}
    assert res.summary == "0 of 2 features drifted. Not checked: b (no values in May)."
    assert res.metrics["coverage"] == pytest.approx(2 / 3)
    strict = vm.FeatureDrift().expect("coverage", vm.eq(1)).run(ds(cur), ds(ref))
    assert strict.status == "fail" and "Coverage" in [c.label for c in strict.conditions]
    assert vm.FeatureDrift().run(ds(ref), ds(ref)).left_out == {}
    wide = [d.assign(**{f"x{i}": d["a"] for i in range(4)}) for d in (cur, ref)]
    wide[0][["x0", "x1", "x2", "x3"]] = np.nan  # too many for a sentence
    res = vm.FeatureDrift().run(ds(wide[0], name="May"), ds(wide[1]))
    assert "b, x0, x1 and 2 more (no values in May)" in res.summary
    assert res.blocks[-1]["rows"] == [[c, "no values in May"] for c in res.left_out]


def test_your_own_check_can_leave_things_out():
    def stores(count):
        few = {f"store {i}": "fewer than 20 rows" for i in range(count, 6)}

        @vm.check("Stores")
        def rates(ctx):
            covered = vm.Coverage("store", count, few)
            return vm.Outcome({"rate": 0.1}, "Fine.", coverage=covered)

        return rates().expect("rate", vm.lt(0.2)).run(frame())

    some, none = stores(4), stores(0)
    assert some.status == "pass" and not some.blocks
    assert some.summary == "Fine. Not checked: store 4 and store 5 (fewer than 20 rows)."
    (table,) = stores(1).blocks  # when there are too many for a sentence
    assert table["title"] == "Not checked" and len(table["rows"]) == 5
    assert none.status == "skip" and none.summary.startswith("No store to check: store 0, store 1")


def test_a_pipeline_can_stop_at_warnings():
    df, gate = frame01(300), vm.Suite("Gate", [vm.MissingValues()])
    with pytest.warns(UserWarning, match="same class"):  # one about the data, and none of a check
        odd = gate.run(ds(df.assign(y=[1, 0, "1"] * 100)))
    assert odd.status == "pass" and odd.raise_if_failed() is odd
    with pytest.raises(vm.ValidationFailed, match="^About your data:\n  'y' holds both 1 and"):
        odd.raise_if_failed(warnings=True)
    gaps = gate.run(ds(df.assign(b=df["b"].where(df.index > 30))))
    assert gaps.status == "warn" and not gaps.doubts and gaps.raise_if_failed() is gaps
    with pytest.raises(vm.ValidationFailed, match="^1 of 1 checks did not pass:\n  Missing val"):
        gaps.raise_if_failed(warnings=True)


@pytest.mark.parametrize("power", [-900, -40, 0, 40, 900])
def test_a_problem_is_one_in_any_unit(power):
    """The label follows a feature that has moved, and the model misses its high values. All of it
    can be in metres or in light years. To multiply by a power of 2 changes no digit."""
    rng, sides = np.random.default_rng(0), []
    for shift, off in ((1.5, 1), (0, 0.1)):
        a = rng.normal(shift, 1, 500)
        df = pd.DataFrame({"a": a, "b": rng.normal(size=500), "y": a + rng.normal(size=500) / 99})
        df["p"] = df["y"].where(a < 1, 1) + rng.normal(size=500) * off
        sides.append(ds(df * 2.0**power, prediction="p", task="regression"))
    wrong = "LabelLeakage FeatureDrift LabelDrift PredictionDrift MultivariateDrift".split()
    wrong += ["RegressionQuality", "BaselineComparison"]
    checks = [getattr(vm, name)() for name in [*wrong, "WeakSegments", "DuplicateRows"]]
    found = {r.id: r.status for r in vm.Suite("All", checks).run(*sides).results}
    assert found == {
        **dict.fromkeys(wrong, "fail"),
        "WeakSegments": "warn",
        "DuplicateRows": "pass",
    }
