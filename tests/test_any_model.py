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

N, SHARES = 240, [0, 0.01, 0.04, 0.4, 0.98, 1]  # rows, and how many of them get a gap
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


def stored(df, model):
    """The same rows with what the model says about each of them, in columns."""
    df, roles = df.assign(p=model.said[df["row"]]), dict(prediction="p")
    if model.proba is not None:
        roles["proba"] = {name: f"p_{name}" for name in model.classes_}
        columns = dict(zip(roles["proba"].values(), model.proba.T))
        df = df.assign(**{c: p[df["row"]] for c, p in columns.items()})
    return ds(df, **ROLES, **roles)


def report(suite, *sides, **settings):
    rep = suite.run(*sides, **settings)
    assert rep.counts["error"] == 0, rep
    return rep


def answered(model, kind, by_proba):
    """True for each answer that is one. An amount has to be a finite number. Of two probabilities,
    one tells the other."""
    if by_proba:
        there = ~pd.isna(model.proba)
        return there.any(axis=1) if there.shape[1] == 2 else there.all(axis=1)
    if kind == "regression":
        return np.isfinite(pd.to_numeric(pd.Series(model.said), errors="coerce").to_numpy(float))
    return ~pd.isna(model.said)


@given(st.data(), KINDS, st.integers(2, 3), st.sampled_from([None, 0.5]), st.booleans())
def test_a_model_and_its_stored_answers_give_one_report(data, kind, classes, threshold, alone):
    model = data.draw(models(kind, classes))
    rated = model.proba is not None
    settings = dict(threshold=threshold if rated and classes == 2 else None)
    sides = [rows(kind, classes, seed) for seed in ((1,) if alone else (1, 2))]
    live = report(SUITE, *(ds(df, **ROLES) for df in sides), model=model, **settings)
    kept = report(STORED, *(stored(df, model) for df in sides), **settings)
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
    for res in live.results:
        assert res.status != "pass" or res.metrics.get("prediction_coverage", 1) >= 0.95, res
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


def rows_behind(model, kind, df):
    """For each kind of score, True for the labelled rows that count for it."""
    known = df["row"][df["y"].notna()]
    said, rated = answered(model, kind, False)[known], np.zeros(len(known), dtype=bool)
    if model.proba is not None:
        rated = answered(model, kind, True)[known]
    both = said & rated  # which is what your own metrics get, if there are any
    return {"prediction": said, "proba": rated, "scorer": both if both.any() else said}


@given(st.data(), KINDS, st.booleans(), st.booleans())
def test_a_score_needs_most_rows_of_each_side_that_it_rests_on(data, kind, alone, compare):
    """Those are 95% of the rows with a label. The two sides have models with gaps of their own."""
    sides, shares, sizes, got = [], {}, [], []
    for start, seed in (("", 1), ("reference_", 2))[: 1 if alone else 2]:
        model, df = data.draw(models(kind)), rows(kind, seed=seed)
        sides.append(stored(df, model))
        behind = rows_behind(model, kind, df)
        sizes.append(behind["scorer"].sum())
        shares.update({f"{start}{k}_coverage": there.mean() for k, there in behind.items()})

    def mine(true, *_):
        got.append(len(true))
        return 1.0

    quality, usual, rests_on = vm.RegressionQuality, "rmse", {"mine": "prediction"}
    if kind == "classification":
        quality, usual, rests_on = vm.ClassificationQuality, "f1", {"mine": "scorer"}
        rests_on["roc_auc"] = "proba"
    score = data.draw(st.sampled_from([usual, *rests_on]))
    limit = vm.near_reference(1e9) if compare else vm.gte(0)
    res = quality({"mine": mine}).expect(score, limit).run(*sides)
    if not sizes[0]:
        assert res.status == "skip" and not got
        return
    assert got == [n for n in sizes if n]
    for name in {*shares} & {*res.metrics}:
        assert res.metrics[name] in (None, pytest.approx(shares[name])), name

    needs, compared = set(), {usual: True, score: compare}  # the check itself compares
    if kind == "classification" and shares.get("reference_proba_coverage", 0) >= 0.95:
        compared.setdefault("roc_auc", True)
    for metric, compares in compared.items():
        share = f"{rests_on.get(metric, 'prediction')}_coverage"
        if not compares:
            needs.add(share)
        elif res.metrics.get(f"reference_{metric}") is not None:
            needs |= {share, f"reference_{share}"}
    few = {name for name in needs if 0 < shares[name] < 0.95}
    assert {c.metric for c in res.conditions if c.metric in shares} == few
    assert not few or res.status != "pass"


@given(st.integers(-900, 900), st.sampled_from([0, 0.3, 2]), st.sampled_from([0.1, 1, 3]))
def test_amounts_get_one_verdict_in_any_unit(power, lean, much):
    """To multiply by a power of 2 changes no digit. So metres or light years change no verdict, and
    each number stays as it is or follows the unit."""
    rng, unit, amounts = np.random.default_rng(0), 2.0**power, ["x", "y", "p"]
    tables = [rows("regression", seed=side) for side in (0, 1)]
    for df, off, wide in zip(tables, (lean, 0), (much, 0.1)):  # one group is harder now
        df["p"] = df["x"] + off + rng.normal(size=N) * np.where(df["g"] == "u", wide, 0.1)
    for df in tables:
        df[[f"{c} there" for c in amounts]] = df[amounts] * unit
    roles = dict(label="y", prediction="p", features=["row", "x", "g"], datetime="when")
    here = report(STORED, *(vm.Dataset(df, **roles) for df in tables))
    roles.update(label="y there", prediction="p there", features=["row", "x there", "g"])
    there = report(STORED, *(vm.Dataset(df, **roles) for df in tables))
    for one, other in zip(here.results, there.results):
        assert one.status == other.status, (one, other)
        for name, value in one.metrics.items():
            both = np.array([value, other.metrics[name]], dtype=float)
            same = [np.isclose(both[0] * k, both[1], 1e-6, 0, equal_nan=True) for k in (1, unit)]
            assert any(same), (one.id, name, both)


@given(st.lists(st.sampled_from(SHARES), min_size=8, max_size=8), KINDS, st.integers(1, 40))
def test_every_part_of_the_data_is_judged_or_named(shares, kind, least):
    """Four groups that are quarters of the time as well, each with gaps of its own."""
    df, rng, part = rows(kind), np.random.default_rng(0), np.arange(N) * 4 // N
    df = df.assign(g=np.array([*"abcd"])[part], when=pd.date_range("2026-01-01", periods=N))
    df["y"] = df["y"].bfill().ffill()  # the gaps are below
    df = df.assign(p=df["y"]).astype({"y": object, "p": object})
    for column, gaps in zip("yp", (shares[:4], shares[4:])):
        df[column] = df[column].where(rng.random(N) >= np.array(gaps)[part])
    data = ds(df, prediction="p", datetime="when", task=kind)
    scored = df[["y", "p"]].notna().all(axis=1).groupby(part).sum()

    res = vm.GroupFairness("g", min_rows=least).run(data)
    fine = "pass" if scored.sum() >= 0.95 * df["y"].notna().sum() else "warn"
    assert res.status == ("skip" if (scored >= least).sum() < 2 else fine), res
    if res.status != "skip":
        judged = {row[0]: row[2] for row in res.blocks[1]["rows"]}
        assert judged == {"abcd"[k]: n for k, n in scored.items() if n >= least}
        assert {*judged} | {*res.left_out} == {*"abcd"} and not {*judged} & {*res.left_out}
        assert res.metrics["coverage"] == len(judged) / 4

    res = vm.QualityOverTime(periods=4, min_rows=least).run(data)
    assert res.status in ("skip", fine), res
    if res.status != "skip":
        chart, known = res.blocks[0], df["when"][df["y"].notna()]
        judged = [chart["x_labels"][x] for x, _ in chart["series"][0]["points"]]
        assert not {*judged} & {*res.left_out} and len(chart["x_labels"]) == 4
        assert res.metrics["coverage"] == len(judged) / (len(judged) + len(res.left_out))
        period = pd.cut(df["when"], pd.date_range(known.min(), known.max(), periods=5), right=False)
        size = df["y"].notna().groupby(period.cat.codes).sum()
        for k, name in enumerate(chart["x_labels"]):
            assert name in (*judged, *res.left_out) or size.get(k, 0) == 0, name
        late = (df["when"] - known.max()) / ((known.max() - known.min()) / 4) > 1
        assert any(name.startswith("after") for name in res.left_out) == (late.sum() >= least)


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


class Boosted:
    """A model that had other answers after its earlier rounds."""

    def __init__(self, rounds):
        self.rounds = rounds
        if all(m.proba is not None for m in rounds):
            self.classes_, self.predict_proba = rounds[-1].classes_, rounds[-1].predict_proba
            self.staged_predict_proba = lambda X: [m.predict_proba(X) for m in rounds]

    def predict(self, X):
        return self.rounds[-1].predict(X)

    def staged_predict(self, X):
        return (m.predict(X) for m in self.rounds)


@given(st.data(), KINDS, st.integers(1, 4), st.integers(1, 30), st.booleans())
def test_a_training_curve_ends_with_the_scores_of_the_model(data, kind, rounds, steps, cut):
    model = Boosted([data.draw(models(kind)) for _ in range(rounds)])
    settings = dict(model=model, threshold=0.5 if cut and hasattr(model, "classes_") else None)
    sides, quality = [ds(rows(kind, seed=seed), **ROLES) for seed in (1, 2)], vm.RegressionQuality()
    if kind == "classification":
        quality = vm.ClassificationQuality()
    score = "rmse" if kind == "regression" else "f1"
    whole = quality.run(*sides, **settings)
    res = vm.TrainingCurve(steps).run(*sides, **settings)
    assert res.status != "error", res
    if res.status == "skip":
        assert whole.status == "skip" or whole.metrics["prediction_coverage"] < 1
        return
    (at, end), best = res.data["curves"]["current"][-1], res.metrics["best_rounds"]
    assert at == rounds
    if whole.status == "skip" or whole.metrics["prediction_coverage"] < 1:
        assert end is None and res.status == "warn"
        return
    assert end == pytest.approx(whole.metrics[score])
    top = next(v for k, v in res.data["curves"]["current"] if k == best)
    worse = end - top if kind == "regression" else top - end
    assert worse >= 0 and (res.status == "pass") == (worse == 0 or worse < 0.05 * top)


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
