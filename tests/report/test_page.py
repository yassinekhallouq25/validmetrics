"""The page of a run, and its exports."""

import json
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import validmetrics as vm
from samples import REPO, ds, frame, frame01, told, with_scores
from validmetrics.checks import __all__ as checks_named
from validmetrics.report.gauges import FIGURES, zones
from validmetrics.report.reasons import REASONS, reason
from validmetrics.report.story import QUALITY, SAME_PROBLEM, same_cause
from validmetrics.report.terms import TERMS


def test_story_and_feature_pages():
    cur, ref = frame(1500, 1, shift=1.2), frame(1500, 2)
    model = LogisticRegression().fit(ref[["a", "b"]], ref["y"])
    kw = dict(features=["a", "b"])
    page = vm.full_suite().run(ds(cur, **kw), ds(ref, **kw), model=model)._payload()
    assert "drifted" in told(page["story"])
    a = page["features"]["a"]
    assert a["notes"][0]["bad"] and any(n["check"] == "FeatureDrift" for n in a["notes"])
    assert a["label"]["current"] and a["data"]["edges"] is not None
    alone = vm.drift_suite().run(ds(cur, **kw), ds(ref, **kw))._payload()  # there are labels
    assert told(alone["story"]).endswith("Whether that hurts the model was not checked here.")
    leak = ref.assign(leak=ref["y"] == "yes")
    page = vm.full_suite().run(ds(leak), ds(leak.sample(frac=1, random_state=0)))._payload()
    assert "away" in told(page["story"])


def test_page_has_its_icon():
    page = vm.integrity_suite().run(ds(frame(200, 1))).to_html()
    icon = re.search(r"data:image/svg\+xml,([^&\"]+)", page)
    assert icon and "%3Csvg" in icon[1] and "</svg>" not in icon[1]


def test_overview_numbers():
    for check, wanted in FIGURES.items():
        assert set(wanted) <= set(getattr(vm, check).labels), check
    cur, ref = frame(1500, 1, shift=1.2), frame(1500, 2)
    model = LogisticRegression().fit(ref[["a", "b"]], ref["y"])
    data = [ds(d, features=["a", "b"]) for d in (cur, ref)]
    rep = vm.full_suite().run(*data, model=model)
    shown = {c["id"]: c["figures"] for c in rep._payload()["checks"]}
    limit = "Fails at or above 30%"
    assert shown["FeatureDrift"] == [["50%", "of features drifted", None, limit]]
    scores = rep["ClassificationQuality"].metrics
    now, before = f"{scores['f1']:.3f}", f"{scores['reference_f1']:.3f}"
    assert shown["ClassificationQuality"][0][:3] == [now, "F1 (macro)", before]
    assert shown["ColumnProfile"] == []


def test_every_problem_says_why_it_matters():
    checks = {name: getattr(vm, name) for name in checks_named}
    judge = {k for k, c in checks.items() if "default_conditions" in vars(c)}
    # These only judge whether enough rows have a prediction, which has a reason of its own.
    judge -= {"GainsCurve", "ThresholdExplorer", "SegmentHeatmap", "GroupBy"}
    assert judge <= set(REASONS) <= set(checks)
    assert reason("MissingValues.by.region") == REASONS["MissingValues"] and not reason("Yours")
    assert all(text.endswith(".") and len(text) < 160 for text in REASONS.values())
    cur, ref = frame(1500, 1, shift=1.2), frame(1500, 2)
    for c in vm.drift_suite().run(ds(cur), ds(ref))._payload()["checks"]:
        assert bool(c["why"]) == (c["status"] in ("fail", "warn")), c["id"]


def test_a_score_of_some_rows_has_another_reason():
    now = with_scores(600)
    now.loc[:200, "p"] = None
    data = vm.Dataset(now, "y", proba="p", features=["g"])
    rep = vm.Suite("", [vm.ClassificationQuality().expect("f1", vm.gte(0.1))]).run(data)
    (page,) = rep._payload()["checks"]
    assert page["status"] == "warn" and page["why"] == REASONS["MissingPredictions"]


def test_problems_lead_to_each_other():
    cur, ref = frame(1500, 1), frame(1500, 2)
    cur.loc[:200, "g"] = "X "
    pages = vm.full_suite().run(ds(cur), ds(ref))._payload()["checks"]
    related = {c["id"]: dict(c["related"]) for c in pages}
    assert related["SpellingVariants"]["NewCategories"] == ["g"]
    assert related["NewCategories"]["SpellingVariants"] == ["g"]
    assert all(one in related[other] for one, found in related.items() for other in found)
    assert related["DuplicateRows"] == {}


def test_problems_with_the_same_cause():
    def notes(*checks):
        return {"notes": [{"check": c, "bad": True} for c in checks]}

    gaps = ("MissingValues", "NewMissingValues")
    one = {"a": notes(*gaps, "FeatureDrift")}
    assert same_cause(one) == dict.fromkeys(gaps, "MissingValues")
    more = {**one, "b": notes("NewMissingValues")}
    assert len(same_cause(more)) == 2  # one has all features of the other
    assert same_cause({**more, "c": notes("MissingValues")}) == {}
    assert same_cause({"a": {"notes": [{"check": c, "bad": False} for c in gaps]}}) == {}
    assert all(hasattr(vm, name) for pair in SAME_PROBLEM for name in pair)
    cur, ref = frame(1500, 1), frame(1500, 2)
    cur.loc[:200, "g"] = "X "
    page = vm.full_suite().run(ds(cur), ds(ref))._payload()
    causes = {c["id"]: c["cause"] for c in page["checks"]}
    assert causes["SpellingVariants"] == causes["NewCategories"] == "SpellingVariants"
    assert causes["DuplicateRows"] is None


def words_of(found):
    """All texts in a part of the page, but no code."""
    if isinstance(found, dict):
        return [
            w for k, v in found.items() if k not in ("fix", "accept", "role") for w in words_of(v)
        ]
    if isinstance(found, (list, tuple)):
        return [w for v in found for w in words_of(v)]
    return [found] if isinstance(found, str) else []


GENERIC = re.compile(
    r"\bthe reference\b|\bcurrent (data|rows?|IDs?)\b|\bReference\b|\bCurrent\b", re.I
)


def test_datasets_are_called_by_their_names(model):
    def run(first, second):
        now, before = frame01(seed=1, shift=1.0), frame01(seed=2)
        now.loc[:9, "c"] = "the reference"  # words of the data stay as they are
        for d in (now, before):
            d["id"], d["at"] = range(len(d)), pd.date_range("2026-01-01", periods=len(d))
        data = [
            vm.Dataset(d, "y", name=name, index="id", datetime="at")
            for d, name in ((now, first), (before, second))
        ]
        return vm.full_suite().run(*data, model=model)

    named = run("May", "April")
    page = named._payload()
    assert page["names"] == ["May", "April"] and page["facts"][0][0] == "May"
    texts = {w for c in page["checks"] for w in words_of(c) if GENERIC.search(w)}
    assert texts == {"the reference"}  # the value in the data
    assert named["ClassificationQuality"].summary.endswith("on April.")
    assert "5% worse than April" in named["ClassificationQuality"].conditions[0].text
    for same in (run(None, None), run("Batch", "Batch")):  # no names, or none that help
        assert same._payload()["names"] == ["Current", "Reference"]
        assert same["ClassificationQuality"].summary.endswith("on the reference.")


def test_a_search_finds_checks_by_their_old_names():
    """The report searches a check's name and ``aka`` for every word that you type."""
    listed = (REPO / "docs" / "CHECKS.md").read_text(encoding="utf-8")
    table = listed.split("\n## Where each Deepchecks check went")[1].split("\n## ")[0]
    rows = re.findall(r"^\| ([A-Z][\w, ]+) \| (.+) \|$", table, flags=re.M)[1:]
    assert len(rows) > 35
    for old_names, ours in rows:
        checks = [getattr(vm, name) for name in re.findall(r"`(\w+)`", ours)]
        known = [f"{c.name} {c.aka}".lower() for c in checks]
        for old in old_names.split(", "):
            words = re.findall(r"[A-Z][a-z]*", old)
            assert any(all(w.lower() in text for w in words) for text in known), old


def test_hard_words_are_explained():
    assert all(meaning.endswith(".") and len(meaning) < 180 for meaning in TERMS.values())
    page = vm.PredictionDrift(method="wasserstein").run(
        ds(frame(seed=1).assign(p=0.2), proba="p"), ds(frame(seed=2).assign(p=0.7), proba="p")
    )
    body = page._as_report().to_html().split('id="data">')[1].split("</script>")[0]
    terms = json.loads(body)["terms"]
    assert "Wasserstein distance" in terms and "RMSE" not in terms


def test_gauges_cover_the_range():
    cur, ref = frame(1500, 1, shift=1.2), frame(1500, 2)
    seen = 0
    for c in vm.full_suite().run(ds(cur), ds(ref))._payload()["checks"]:
        for g in c["gauges"]:
            if g.get("zones"):
                seen += 1
                assert g["low"] <= g["value"] <= g["high"], (c["id"], g)
                assert g["zones"][0]["from"] == g["low"] and g["zones"][-1]["to"] == g["high"]
                assert all(a["to"] == b["from"] for a, b in zip(g["zones"], g["zones"][1:]))
    assert seen > 10 and zones([], 0, 1) == [{"from": 0, "to": 1, "status": "pass"}]


def test_page_tells_every_condition():
    own = vm.FeatureDrift().expect("drifted_share", vm.lt(0.9))
    own.expect("drifted_share", vm.lt(0.2), severity="warn")
    data = [ds(frame(1500, seed, shift=shift)) for seed, shift in ((1, 1.2), (2, 0))]
    rep = vm.Suite("Mine", [own, vm.ColumnProfile()]).run(*data)
    drift, profile = rep._payload()["checks"]
    share = next(g for g in drift["gauges"] if g["metric"] == "drifted_share")
    assert share["status"] == "warn" and share["limit"] == "Warns at or above 20%"
    assert share["limits"] == ["Warns at or above 20%", "Fails at or above 90%"]
    assert profile["status"] == "info" and profile["gauges"] == []
    without_scripts = rep.to_html().split("<noscript>")[1].split("</noscript>")[0]
    assert "Share of drifted features: Warns at or above 20%, Fails at or" in without_scripts


def test_html_is_safe_and_json_is_strict(tmp_path):
    evil = "</script><img src=x onerror=alert(1)>{{js}}"
    df = frame01().rename(columns={"a": evil})
    df.loc[:5, "c"] = evil
    rep = vm.full_suite().run(vm.Dataset(df, "y"), vm.Dataset(df.copy(), "y"))
    page = rep.to_html()
    body = page.split('id="data">')[1].split("</script>")[0]
    drift = next(c for c in json.loads(body)["checks"] if c["id"] == "FeatureDrift")
    assert evil in {i["name"] for i in drift["blocks"][0]["items"]}
    assert "<img src=x" not in page
    assert "srcdoc=" in rep._repr_html_()
    # What Jupyter leaves of it in a notebook that it doesn't trust.
    assert rep._repr_html_().endswith("yourself, or trust it.</iframe>")
    json.loads(rep.to_json(tmp_path / "r.json"), parse_constant=lambda c: pytest.fail(c))


def test_names_that_look_like_a_place_in_the_page():
    """The page is a template with such places, and what goes there can hold one too."""
    df = frame01().rename(columns={"a": "{{data}}", "b": "{{css}}", "c": "{{js}}"})
    df["{{data}}"] = df["{{css}}"]  # so that the finding names them
    suite = vm.Suite("{{data}} {{title}}", vm.integrity_suite())
    page = suite.run(vm.Dataset(df, "y", name="{{css}}")).to_html()
    shown = json.loads(page.split('id="data">')[1].split("</script>")[0])
    assert shown["title"] == "{{data}} {{title}}" and "{{css}}" in shown["features"]
    assert page.count('"checks":[') == page.count("<style>") == 1


def test_a_chart_that_fails_costs_no_result(monkeypatch):
    def broken(*_):
        raise ZeroDivisionError("odd")

    monkeypatch.setattr("validmetrics.report.profiles.histogram", broken)
    with pytest.warns(UserWarning, match=r"No chart for 'a' \(ZeroDivisionError: odd\)"):
        rep = vm.integrity_suite().run(frame01()[["a"]])
    assert rep.passed and rep.features["a"]["data"] is None and rep.to_html()


def test_a_report_without_results_says_why(tmp_path):
    """Checks for another kind of data are left out, and sometimes that is all of them."""
    amounts = vm.Suite("Errors", [vm.RegressionQuality(), vm.RegressionErrors()])
    rep = amounts.run(ds(frame01().assign(p=lambda d: d["y"]), prediction="p"))
    assert rep.results == [] and not rep.passed
    why = "No check fits these data. Prediction quality only applies to regression."
    assert repr(rep).startswith(f"Errors: {why}") and rep._payload()["story"][0].startswith(why)
    with pytest.raises(vm.ValidationFailed, match="Nothing was judged. No check fits"):
        rep.raise_if_failed()
    assert "No check fits" in rep.to_html()
    assert repr(vm.Suite("Empty", []).run(frame01())) == "Empty: There are no checks."


def test_two_checks_of_a_kind_are_two_in_a_table():
    checks = [vm.MissingValues().only(c).named(f"Gaps in {c}") for c in "ab"]
    suite = vm.Suite("Mine", [*checks, vm.DuplicateRows(), vm.DuplicateRows()])
    report = suite.run(frame(200).assign(a=None))
    table = report.to_frame()
    assert [*table["check"]] == ["Gaps in a", "Gaps in b", "DuplicateRows", "DuplicateRows (2)"]
    assert [*table["status"][:2]] == ["fail", "pass"]
    assert all(report[r.check].summary == r.finding for r in table.itertuples())


def test_every_suite_gives_strict_json():
    cur, ref = frame(300, 1), frame(300, 2)
    cur["when"] = ref["when"] = pd.date_range("2026-01-01", periods=300)
    for suite in vm.suites.SUITES.values():
        rep = suite().run(ds(cur, datetime="when"), ds(ref, datetime="when"))
        assert rep.counts["error"] == 0, rep
        json.loads(rep.to_json(), parse_constant=lambda c: pytest.fail(c))
        rep.to_html(), rep.to_html(compact=True)


@pytest.mark.parametrize(
    "now, limits, first",
    [
        ({"new": 1}, {"new_columns": 0}, "1 column is new, which breaks your limit."),
        ({"a": None}, {}, "1 column is missing. Fix that first"),
        ({"a": None, "b": None}, {}, "2 columns are missing. Fix that first"),
        ({"a": "x"}, {"changed_types": 0}, "1 column has another type. Fix that first"),
        ({"a": None, "b": "x", "new": 1}, {}, "1 column is missing and 1 column has another type."),
        ({"new": 1}, {"new_columns": 1}, "The scores of the model were not judged"),
    ],
)
def test_the_story_tells_what_is_wrong_with_the_columns(now, limits, first):
    schema, before = vm.SchemaMatch(), frame(300).assign(p=lambda d: d["y"])
    for metric, most in limits.items():
        schema.expect(metric, vm.lte(most))
    current = before.assign(**{c: v for c, v in now.items() if v is not None})
    current = current.drop(columns=[c for c, v in now.items() if v is None])
    suite = vm.Suite("Mine", [schema, vm.ClassificationQuality().without_defaults()])
    rep = suite.run(ds(current, prediction="p"), ds(before, prediction="p"))
    assert told(rep._payload()["story"]).startswith(first)


def test_the_story_and_the_checks_agree_on_a_drop():
    checks = [vm.ClassificationQuality(), vm.RegressionQuality(), vm.MultilabelQuality("y", "p")]
    assert {c.id for c in checks} == set(QUALITY)
    every_row = vm.Measured({"prediction_coverage": 1.0})
    for check in checks:
        score, warn = QUALITY[check.id], check.default_conditions(every_row)[0]
        assert (warn.metric, warn.severity) == (score.metric, "warn")
        same = vm.no_worse_than_reference(score.tolerance, score.more_is_better)
        assert warn.op.code == same.code


def test_the_story_only_says_dropped_when_it_did():
    rng = np.random.default_rng(0)

    def batch(right, seed, shift=0.0, **kw):
        df = frame(2000, seed, shift)
        wrong = np.where(df["y"] == "yes", "no", "yes")
        return ds(df.assign(p=np.where(rng.random(2000) < right, df["y"], wrong)), prediction="p")

    def told_of(cur, ref, limit=None):
        quality = vm.ClassificationQuality()
        quality = quality.expect("f1", vm.gte(limit)) if limit else quality
        rep = vm.Suite("Mine", [quality, vm.FeatureDrift()]).run(cur, ref)
        return told(rep._payload()["story"])

    good, bad = batch(0.9, 1), batch(0.6, 2)
    unscored = ds(frame(2000, 3))
    assert told_of(bad, good).startswith("Quality dropped although the features did not drift.")
    assert told_of(bad, good, limit=0.95).startswith("Quality dropped although")
    no_better = told_of(batch(0.6, 4), bad, limit=0.95)
    assert no_better == "Quality misses your limit, and it was hardly better on the reference."
    assert told_of(bad, unscored, limit=0.95) == "Quality misses your limit."
    moved = batch(0.6, 5, shift=1.5)
    assert told_of(moved, good) == "Quality dropped and the data drifted."
    but = "The data drifted and quality dropped, but it still keeps to your limit."
    assert told_of(moved, good, limit=0.5) == but
    better = batch(0.9, 6, shift=1.5)
    assert told_of(better, bad) == "The data drifted, but quality held up."
    assert "the data drifted. Whether that is the reason" in told_of(moved, unscored, limit=0.95)
    assert "no reference score" in told_of(better, unscored, limit=0.5)
    needs = vm.Suite("Mine", [vm.ClassificationQuality().require(), vm.FeatureDrift()])
    rep = needs.run(unscored, good)  # it fails, and that tells nothing about quality
    assert rep["ClassificationQuality"].status == "fail" and not rep._payload()["story"]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_the_story_needs_enough_rows_to_say_that_quality_held_up(task):
    """A limit such as f1 >= 0.8 needs no reference, so the check passes without a word about it."""
    limit = {"classification": ("f1", vm.gte(0.8)), "regression": ("rmse", vm.lt(1))}[task]
    quality = vm.ClassificationQuality() if task == "classification" else vm.RegressionQuality()
    suite = vm.Suite("Mine", [quality.expect(*limit), vm.FeatureDrift()])

    def told_of(now, before):
        """How many rows of the 1,000 on each side have a prediction, or how many rows there are."""
        sides = []
        for (rows, said), seed, shift in ((now, 1, 1.5), (before, 2, 0)):
            df = frame(rows, seed, shift)
            df["p"] = df["y"].where(df.index % 9 > 0, df["y"].shift(1))  # one in nine is a guess
            if task == "regression":
                df = df.assign(y=df["a"], p=df["a"] + df["b"] / 9)
            df["p"] = df["p"].where(df.index < said)
            sides.append(ds(df, prediction="p", task=task))
        rep = suite.run(*sides)
        assert rep.results[0].status == "pass" and rep.results[1].status == "fail", rep
        assert told(rep._payload()["story"]) == told(rep._payload(compact=True)["story"])
        return told(rep._payload()["story"])

    unknown = "but too few rows have a score to tell whether it changed."
    assert told_of((1000, 1000), (1000, 1000)) == "The data drifted, but quality held up."
    assert told_of((1000, 1000), (1000, 960)) == "The data drifted, but quality held up."
    for before in ((1000, 2), (1000, 900), (25, 25)):
        said = told_of((1000, 1000), before)
        # The other error is still compared.
        last = "on too few rows to rule out a change that matters."
        few = task == "regression" and before == (25, 25)
        assert said.endswith(last if few else unknown)


def test_the_story_tells_better_from_good_enough():
    """Better than the reference, worse, and about the same, where all of them miss the limit."""

    def told_of(now, before, check, task="classification"):
        df = frame(1000)
        if task == "regression":  # now and before are the errors
            y = df["a"] * 5
            sides = [df.assign(y=y, p=y + error) for error in (now, before)]
        else:  # how many answers are right
            wrong = np.where(df["y"] == "yes", "no", "yes")
            sides = [
                df.assign(p=np.where(df.index < 1000 * share, df["y"], wrong))
                for share in (now, before)
            ]
        rep = vm.Suite("Mine", [check]).run(*(ds(d, prediction="p", task=task) for d in sides))
        assert rep.results[0].status == "fail", rep
        return told(rep._payload()["story"])

    def f1(**kw):
        return vm.ClassificationQuality().expect("f1", vm.gte(0.99), **kw)

    improved = "F1 (macro) improved from 0.000 to 0.950, but remains below your required minimum "
    assert told_of(0.95, 0.0, f1()).startswith(improved + "of 0.990.")
    assert told_of(0.8, 0.95, f1()).startswith("Quality dropped: F1 (macro) went from 0.950 to 0.8")
    same = "Quality misses your limit, and it was {} better on the reference."
    assert told_of(0.95, 0.955, f1()) == same.format("hardly")
    assert told_of(0.955, 0.95, f1()) == told_of(0.95, 0.95, f1()) == same.format("no")
    recall = vm.ClassificationQuality().expect("recall.yes", vm.gte(0.99))
    assert told_of(0.95, 0.5, recall).startswith("Recall of yes improved from ")
    rmse = vm.RegressionQuality().expect("rmse", vm.lt(1))
    assert told_of(2.0, 8.0, rmse, "regression") == (
        "RMSE improved from 8 to 2, but remains above your allowed maximum of 1."
    )
    assert told_of(8.0, 2.0, rmse, "regression") == "Quality dropped: RMSE went from 2 to 8."


@pytest.mark.parametrize("side", ["now", "before"])
def test_the_story_does_not_take_a_missing_prediction_for_a_bad_one(side):
    df = frame(400).assign(p=lambda d: d["y"])
    rows = {"now": 400, "before": 400, side: 100}
    sides = (ds(df.assign(p=df["p"].where(df.index < n)), prediction="p") for n in rows.values())
    rep = vm.Suite("Mine", [vm.ClassificationQuality()]).run(*sides)
    assert rep.status == "warn" and told(rep._payload()["story"]) == ""


def test_a_text_that_reads_like_a_gap_is_told_apart_everywhere():
    """In one dataset the text is common, and in the other the column is empty just as often."""

    def table(seed, text, gap):
        rng, kinds = (
            np.random.default_rng(seed),
            np.array(["(missing)", None, "other"], dtype=object),
        )
        group = rng.choice(kinds, 1200, p=[text, gap, 1 - text - gap])
        y = np.where(group == "(missing)", "yes", rng.choice(["yes", "no"], 1200))
        df = pd.DataFrame({"g": group, "x": rng.normal(size=1200), "y": y, "p": y})
        df["when"] = pd.date_range("2026-01-01", periods=1200, freq="60min")
        return ds(df, prediction="p", datetime="when", features=["g", "x"])

    now, before = table(1, 0.05, 0.5), table(2, 0.5, 0.05)
    suite = vm.full_suite() + vm.GroupFairness("g") + vm.GroupFairness("x", control="g")
    rep = suite.run(now, before)
    assert rep.counts["error"] == 0, rep
    assert "\ue000" not in rep.to_html() and "\ue000" not in rep.to_json()  # what stands for a gap
    assert rep["FeatureDrift"].status == "fail" and "g" in rep["FeatureDrift"].features
    page = rep.features["g"]
    names = {"(missing)", "(missing value)", "other"}
    assert {*page["data"]["labels"]} == {*page["label"]["labels"]} == names
    shares = dict(zip(page["data"]["labels"], page["data"]["current"]))
    assert shares["(missing)"] < 0.1 and shares["(missing value)"] > 0.4
    share_of_yes = dict(zip(page["label"]["labels"], page["label"]["current"]))
    assert share_of_yes["(missing)"] == 1 and share_of_yes["(missing value)"] < 0.7
    assert page["time"]["title"] == "Share of (missing) over time"
