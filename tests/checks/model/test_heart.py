"""A model that knows the reference by heart is not a model that got worse."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

import validmetrics as vm
from samples import ds

SAID = "knows its reference rows by heart"


def table(seed: int, amount: bool, rows: int = 1500) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(rows, 5)), columns=list("abcde"))
    d["y"] = 2 * d["a"] + np.sin(2 * d["b"]) + d["c"] * d["d"] + rng.normal(size=rows)
    return d if amount else d.assign(y=np.where(d["y"] > 0.5, "yes", "no"))


def quality(amount: bool):
    return (vm.RegressionQuality if amount else vm.ClassificationQuality)()


@pytest.fixture(scope="module", params=[False, True], ids=["classes", "amounts"])
def learned(request):
    """(amounts or classes, a forest, the rows it learned from)"""
    amount, make = request.param, [RandomForestClassifier, RandomForestRegressor][request.param]
    train = table(0, amount)
    return amount, make(60, random_state=0).fit(train[list("abcde")], train["y"]), train


def test_its_training_rows_only_make_it_warn(learned):
    amount, model, train = learned
    res = quality(amount).run(ds(table(1, amount)), ds(train), model=model)
    assert res.status == "warn" and SAID in res.summary
    assert {c.severity for c in res.conditions} == {"warn"}
    fair = quality(amount).run(ds(table(1, amount)), ds(table(2, amount)), model=model)
    assert fair.status == "pass" and SAID not in fair.summary
    mine = "rmse" if amount else "f1"
    strict = quality(amount).expect(mine, vm.lte(0.1) if amount else vm.gte(0.99))
    assert strict.run(ds(table(1, amount)), ds(train), model=model).status == "fail"


@pytest.mark.parametrize("seen", [False, True], ids=["new rows", "its training rows"])
def test_a_world_that_changed_still_fails(learned, seen):
    amount, model, train = learned
    old, now = train if seen else table(2, amount), table(1, amount)
    now["a"] = -now["a"]
    res = quality(amount).run(ds(now), ds(old), model=model)
    assert res.status == "fail" and SAID not in res.summary


def test_a_broken_model_still_fails(learned):
    amount, model, train = learned
    old, now = (d.assign(p=model.predict(d[list("abcde")])) for d in (train, table(1, amount)))
    now["p"] = now["p"].iloc[::-1].to_numpy()
    task = "regression" if amount else "classification"
    res = quality(amount).run(*(ds(d, prediction="p", task=task) for d in (now, old)))
    assert res.status == "fail" and SAID not in res.summary


def test_too_little_to_tell(learned):
    """A few rows of the reference, or no feature, prove nothing. So the check stays strict."""
    amount, model, train = learned
    task = "regression" if amount else "classification"
    old, now = (d.assign(p=model.predict(d[list("abcde")])) for d in (train, table(1, amount)))
    bare = [ds(d[["y", "p"]], prediction="p", task=task) for d in (now, old)]
    assert quality(amount).run(*bare).status == "fail"
    few = [ds(d, prediction="p", task=task) for d in (now, old.head(90))]
    assert SAID not in quality(amount).run(*few).summary


def test_being_surer_about_known_rows_is_no_failure():
    def rows(seed, more=0.0):
        rng = np.random.default_rng(seed)
        d = pd.DataFrame(rng.normal(size=(2000, 4)), columns=list("abcd"))
        d["a"] += more
        return d.assign(y=1.5 * d["a"] + 0.5 * d["b"] + rng.normal(size=2000) * 3)

    train = rows(0)
    for d in (train, new := rows(1), moved := rows(2, 1.5)):
        d["y"] = np.where(d["y"] > 0, "yes", "no")
    model = RandomForestClassifier(60, random_state=0).fit(train[list("abcd")], train["y"])
    res = vm.PredictionDrift().run(ds(new), ds(train), model=model, positive="yes")
    assert res.metrics["strength"] >= 2 and res.status == "warn" and SAID in res.summary
    # When the answers of the small tree move as well, it is the data that moved.
    res = vm.PredictionDrift().run(ds(moved), ds(train), model=model, positive="yes")
    assert res.status == "fail" and SAID not in res.summary


def test_a_few_huge_values_hide_nothing():
    """The RMSE of prices depends on a few houses, so it can miss that all others got harder."""

    def houses(seed):
        d = table(seed, amount=True, rows=2000)
        return d.assign(y=np.exp(12 + 0.25 * d["y"]))

    found = []
    for seed in range(4):
        train, now = houses(100 + seed), houses(seed)
        model = RandomForestRegressor(30, random_state=0).fit(train[list("abcde")], train["y"])
        mixed = np.random.default_rng(0).choice(len(now), len(now) // 5, replace=False)
        wrong = now.copy()
        wrong.loc[mixed, "y"] = np.random.default_rng(1).permutation(now.loc[mixed, "y"])
        for d in (now, wrong):
            found.append(vm.RegressionQuality().run(ds(d), ds(train), model=model).status)
    assert found == ["warn", "fail"] * 4


@pytest.mark.parametrize(
    "answer, status",
    [(False, "fail"), (True, "warn"), (None, "warn"), (np.False_, "fail"), (np.True_, "warn")],
)
def test_you_can_say_whether_the_model_learned_from_the_reference(answer, status):
    """Errors that doubled, in a table where nothing explains the target."""
    rng, y = np.random.default_rng(0), np.tile([0.0, 100.0], 500)

    def side(off, **more):
        df = pd.DataFrame({"x": rng.normal(size=1000), "y": y, "p": y + off})
        return ds(df, prediction="p", task="regression", **more)

    res = vm.RegressionQuality().run(side(2), side(1, trained_on=answer))
    assert res.status == status and ("trained_on=False" in res.summary) == (answer is None)
    for wrong in ("no", 0, 1):
        with pytest.raises(ValueError, match="trained_on"):
            side(1, trained_on=wrong)


def test_the_seed_does_not_decide_whether_it_fails():
    """Two small trees tell whether the data got harder. One alone depended on its rows."""
    train, new = (table(seed, False, 3000) for seed in (0, 1))
    for d in (train, new):  # a rare class, where trees that weigh both alike find more of it
        rng = np.random.default_rng(len(d))
        d["y"] = np.where(
            d["a"] + 0.5 * d["c"] * d["d"] + rng.normal(size=len(d)) * 1.5 > 2, "yes", "no"
        )
    model = RandomForestClassifier(60, min_samples_leaf=8, random_state=0)
    model.fit(train[list("abcde")], train["y"])
    said = {
        quality(False).run(ds(new), ds(train), model=model, seed=seed, positive="yes").status
        for seed in range(6)
    }
    assert said == {"warn"}


@pytest.fixture
def forest():
    """(new rows, the training rows, held-out rows) with what a forest says about them"""
    train, X = table(0, False), list("abcde")
    model = RandomForestClassifier(60, random_state=0).fit(train[X], train["y"])
    tables = (table(1, False), train, table(2, False))
    return [ds(d.assign(p=model.predict(d[X])), prediction="p") for d in tables]


def test_a_softened_failure_tells_what_it_was(forest):
    """A warning that would have been a failure must not look like any other."""
    now, train, held_out = forest
    res = vm.ClassificationQuality().run(now, train)
    assert (res.status, res.original_status) == ("warn", "fail")
    assert "By its usual limit this fails. It only warns, because the model probably" in res.summary
    gave_way = [c for c in res.conditions if c.softened]
    assert gave_way and all("but only warns here" in c.text for c in gave_way)
    assert gave_way[0].status == gave_way[0].severity == "warn"
    assert "fail" not in res.accept and res.accept.count('"f1"') <= 1
    fair = vm.ClassificationQuality().run(now, held_out)
    assert fair.original_status == "" and "usual limit" not in fair.summary


def test_a_limit_of_yours_never_gives_way(forest):
    now, train, _ = forest
    strict = vm.ClassificationQuality().expect("f1", vm.gte(0.99))
    beside = vm.ClassificationQuality().expect("f1", vm.no_worse_than_reference(0.05))
    for check in (strict, beside):
        res = check.run(now, train)
        assert res.status == "fail" and res.original_status == ""


def test_a_monitor_names_what_was_softened(forest, tmp_path):
    now, train, _ = forest
    suite = vm.Suite("quality", [vm.ClassificationQuality()])
    with pytest.warns(UserWarning, match="Did the model learn from these rows"):
        monitor = vm.Monitor(train, history=tmp_path / "a", suite=suite)
    for day in ("2026-01-01", "2026-01-02", "2026-01-03"):
        result = monitor.check(now, at=day)
        assert result.softened == ["Prediction quality"] and not result.alerts
        assert "Fails by its usual limit, and only warns: Prediction quality" in result.message()
    stored = monitor.history.runs()[-1]["checks"][0]
    assert (stored["status"], stored["original_status"]) == ("warn", "fail")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        train.trained_on = False  # they are not new to it, but you said so
        sure = vm.Monitor(train, history=tmp_path / "b", suite=suite)
    first, second = (sure.check(now, at=day) for day in ("2026-01-01", "2026-01-02"))
    assert not first.alerts and second.alerts and not second.softened
