"""What holds for any model, however few answers it has and however it writes them.

Hypothesis makes the models up, in the same way as the tables of ``test_any_data.py``.
"""

import tempfile

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds

pytest.importorskip("hypothesis")

from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

N, SHARES = 240, [0, 0.01, 0.4, 0.98, 1]  # rows, and how many of them get a gap
GAPS = {"classification": [None, np.nan, pd.NA]}
GAPS["regression"] = [*GAPS["classification"], np.inf, -np.inf]
KINDS, NAMES = st.sampled_from([*GAPS]), ["no", "yes", "maybe"]


def below_each_other(said):
    return np.asarray(said).reshape(-1, 1)


def nested(said):
    return [[v] for v in said]


FORMS = st.sampled_from([np.asarray, list, pd.Series, below_each_other, nested])


class Recorded:
    """Has an answer ready for each value of ``row``, which is one of the features."""

    proba, how = None, "made for one test"

    def __init__(self, said, form=np.asarray):
        self.said, self.form = np.asarray(said, dtype=object), form

    def __repr__(self):
        return f"{type(self).__name__}({self.how})"

    def predict(self, X):
        return self.form(self.said[X["row"].to_numpy(dtype=int)])


class Rated(Recorded):
    """The same with probabilities, one column for each class."""

    def __init__(self, said, proba, classes, form=np.asarray, table=np.asarray):
        super().__init__(said, form)
        self.proba, self.classes_, self.table = proba, classes, table

    def predict_proba(self, X):
        return self.table(self.proba[X["row"].to_numpy(dtype=int)])


@st.composite
def models(draw, kind, classes=2):
    rng, how = np.random.default_rng(draw(st.integers(0, 9))), []

    def with_gaps(values):
        share, gap = draw(st.sampled_from(SHARES)), draw(st.sampled_from(GAPS[kind]))
        how.append(f"{share:.0%} {gap}")
        out = np.array(values, dtype=object)
        out[rng.random(N) < share] = gap
        return out

    form, names = draw(FORMS), NAMES[:classes]
    if kind == "regression":
        model = Recorded(with_gaps(rng.random(N) * draw(st.sampled_from([0, 1]))), form)
    else:
        p = rng.dirichlet(np.ones(classes), N)
        model = Recorded(with_gaps(np.array(names)[p.argmax(axis=1)]), form)
        if draw(st.booleans()):
            table = draw(st.sampled_from([np.asarray, pd.DataFrame]))
            proba = np.column_stack([*map(with_gaps, p.T)])
            model = Rated(model.said, proba, names, form, table)
    model.how = ", ".join([form.__name__, *how])
    return model


def rows(kind, classes=2, seed=1):
    rng = np.random.default_rng(seed)
    x, noise = rng.normal(size=N), rng.normal(size=N)
    df = pd.DataFrame({"row": rng.permutation(N), "x": x, "g": rng.choice(["u", "v"], N)})
    df["when"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 5000, N), unit="min")
    df["y"] = x + noise
    if kind == "classification":
        df["y"] = np.array(NAMES)[np.digitize(x + noise, [0, 1][: classes - 1])]
    df["y"] = df["y"].where(rng.random(N) > 0.1)
    return df


CHECKS = [
    check
    for check in vm.full_suite().checks
    if check.group == "Model" and check.id not in ("PredictionSpeed", "ModelInfo")
]
SUITE = vm.Suite("Answers", [*CHECKS, vm.PredictionDrift(), vm.GroupFairness("g")])
STORED = SUITE.without([check.id for check in SUITE.checks if "model" in check.requires])
BY_PROBA = ("ThresholdExplorer", "GainsCurve", "Calibration")
ROLES = dict(features=["row", "x", "g"], datetime="when")


def report(suite, *sides, **settings):
    rep = suite.run(*sides, **settings)
    assert rep.counts["error"] == 0, rep
    return rep


def answered(model, kind, by_proba):
    """True for each answer that is one. An amount has to be a finite number."""
    if by_proba:
        return ~pd.isna(model.proba).any(axis=1)
    if kind == "regression":
        return np.isfinite(pd.to_numeric(pd.Series(model.said), errors="coerce").to_numpy(float))
    return ~pd.isna(model.said)


@given(st.data(), KINDS, st.integers(2, 3), st.sampled_from([None, 0.5]), st.booleans())
def test_a_model_and_its_stored_answers_give_one_report(data, kind, classes, threshold, alone):
    model = data.draw(models(kind, classes))
    rated = model.proba is not None
    settings = dict(threshold=threshold if rated and classes == 2 else None)
    sides = [rows(kind, classes, seed) for seed in ((1,) if alone else (1, 2))]
    stored, roles = [df.assign(p=model.said[df["row"]]) for df in sides], dict(prediction="p")
    if rated:
        roles["proba"] = {name: f"p_{name}" for name in model.classes_}
        columns = dict(zip(roles["proba"].values(), model.proba.T))
        stored = [df.assign(**{c: p[df["row"]] for c, p in columns.items()}) for df in stored]
    live = report(SUITE, *(ds(df, **ROLES) for df in sides), model=model, **settings)
    kept = report(STORED, *(ds(df, **ROLES, **roles) for df in stored), **settings)
    assert live.meta["task"] == kept.meta["task"] == kind
    for res in kept.results:  # up to the last digit, because the classes can come in another order
        assert res.metrics == pytest.approx(live[res.id].metrics), res.id

    order, known = sides[0]["row"], sides[0]["y"].notna().to_numpy()
    nothing, missing = True, {}
    for name, by_proba in (("prediction", settings["threshold"] is not None), ("proba", True)):
        want = None, None
        if rated or not by_proba:
            there = answered(model, kind, by_proba)[order]
            nothing &= not there.any()
            missing[name] = (known & ~there).sum()
            want = pytest.approx(1 - missing[name] / known.sum()), missing[name]
        for res in live.results:  # the drift needs no label, so there it is a share of all rows
            if f"{name}_coverage" in res.metrics and res.id != "PredictionDrift":
                found = tuple(res.metrics[k] for k in (f"{name}_coverage", f"missing_{name}s"))
                assert found == want, res.id
    quality = live["RegressionQuality" if kind == "regression" else "ClassificationQuality"]
    assert quality.status != "pass" or quality.metrics["prediction_coverage"] >= 0.95
    for res in live.results:
        if res.id not in (*BY_PROBA, "PredictionDrift") and res.status != "skip":
            assert ("no prediction" in res.summary) == (missing["prediction"] > 0), res
    if nothing:
        assert {res.status for res in live.results} == {"skip", "fail"}, live


@given(st.data(), KINDS, st.integers(2, 3))
def test_a_saved_reference_keeps_what_the_model_said(data, kind, classes):
    model = data.draw(models(kind, classes))
    now, before = (ds(rows(kind, classes, seed), **ROLES) for seed in (1, 2))
    with tempfile.TemporaryDirectory() as folder:
        saved = vm.Reference(before, model).save(f"{folder}/reference.json.gz")
        kept = vm.Reference.load(saved).dataset
    live, stored = (report(SUITE, now, side, model=model) for side in (before, kept))
    for res in live.results:
        assert res.metrics == pytest.approx(stored[res.id].metrics), res.id


@given(st.data())
def test_a_limit_on_a_score_only_holds_for_most_of_the_rows(data):
    model, df = data.draw(models("classification")), rows("classification")
    check = vm.ClassificationQuality().expect("f1", vm.gte(0)).expect("roc_auc", vm.gte(0))
    res, known = check.run(ds(df, **ROLES), model=model), df["row"][df["y"].notna()]
    shares = [answered(model, "classification", False)[known].mean(), 0]
    if model.proba is not None:
        shares[1] = answered(model, "classification", True)[known].mean()
    assert (res.status == "pass") == (min(shares) >= 0.95), res


@given(st.data(), KINDS, st.sampled_from([None, 0.5]))
def test_a_model_with_a_gap_never_wins(data, kind, threshold):
    model, df = data.draw(models(kind)), rows(kind)
    threshold = None if model.proba is None else threshold
    other = Rated(["no"] * N, np.tile([0.9, 0.1], (N, 1)), NAMES[:2])
    if kind == "regression":
        other = Recorded(np.zeros(N))
    check = vm.ModelComparison({"it": model, "other": other})
    res = check.run(ds(df, **ROLES), threshold=threshold)
    assert res.status == "info", res
    if answered(model, kind, threshold is not None)[df["row"][df["y"].notna()]].all():
        assert res.left_out == {} and res.metrics["score.it"] is not None
    else:
        assert [*res.left_out] == ["it"] and res.summary.startswith("Only other has a score")
        assert res.metrics["lead"] is res.metrics["score.it"] is None


WAYS = {"1": int, "1.0": float, "'1'": str, "True": bool, "'True'": lambda k: str(bool(k))}


@given(st.lists(st.sampled_from([*WAYS]), min_size=3, max_size=3), st.integers(2, 3), st.booleans())
def test_a_class_counts_the_same_however_it_is_written(ways, classes, live):
    """In the label, in the prediction, and among the classes that the model knows."""
    if classes == 3:  # which can't be yes or no
        ways = ["1" if "True" in way else way for way in ways]
    df, rng = rows("classification"), np.random.default_rng(0)
    true, p = rng.integers(0, classes, N), rng.dirichlet(np.ones(classes) / 2, N)

    def scores(*ways):
        def written(codes, way):
            return np.array([WAYS[way](k) for k in codes], dtype=object)

        label, said = written(true, ways[0]), written(p.argmax(axis=1), ways[1])
        names = [WAYS[ways[2]](k) for k in range(classes)]
        data, model, roles = df.assign(y=pd.Series(label).where(df["y"].notna())), None, {}
        if live:
            model = Rated(said, p, names)
        else:
            columns = {f"p{k}": p[df["row"], k] for k in range(classes)}
            data = data.assign(p=said[df["row"]], **columns)
            roles = dict(prediction="p", proba=dict(zip(names, columns)))
        rep = report(SUITE, ds(data, task="classification", **ROLES, **roles), model=model)
        assert rep.meta["classes"] == classes
        # Those of one class are called as in the label, such as "f1.True".
        return {r.id: {k: v for k, v in r.metrics.items() if "." not in k} for r in rep.results}

    plain = scores("'1'", "'1'", "'1'")
    for name, metrics in scores(*ways).items():
        assert metrics == pytest.approx(plain[name]), name
