"""Datasets, and the roles of their columns."""

import re
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import validmetrics as vm
from samples import ds, frame, frame01
from validmetrics.snippets import source


def test_dataset_rejects_bad_input():
    with pytest.raises(ValueError, match="not found"):
        vm.Dataset(frame01(), "missing")
    with pytest.raises(ValueError, match="empty"):
        vm.Dataset(frame01().head(0))
    with pytest.raises(TypeError):
        vm.Dataset([1, 2])
    with pytest.raises(ValueError, match="has nan as its name"):
        vm.Dataset(frame01().rename(columns={"a": np.nan}))


@pytest.mark.parametrize("form", ["g", pd.Index(["g"]), np.array(["g"]), ("g",), {"g": 1}.keys()])
def test_columns_can_be_listed_in_any_way(form):
    """``df.select_dtypes("object").columns`` is an Index, and one name alone is a list of one."""
    df = frame(100)
    roles = dict(cat_features=form, text_features=form, features=form, proba=form)
    for role, given in roles.items():
        data = vm.Dataset(df, **{role: given})
        assert (data.proba_columns if role == "proba" else getattr(data, role)) == ["g"], role


@pytest.mark.parametrize("role", ["label", "prediction", "proba", "datetime", "index"])
def test_the_name_of_a_column_and_not_its_values(role):
    df = frame(100)
    for values in (df["a"], df["a"].to_numpy(), *([] if role == "proba" else [["a"]])):
        with pytest.raises(TypeError, match=f"^{role} takes the name of a column"):
            vm.Dataset(df, **{role: values})


def test_a_column_has_one_role():
    """A model that is compared with itself, or that is given the answer, looks perfect."""
    df = frame01().assign(p=0.5, q=0.5, when=pd.Timestamp("2026-01-01"))
    for wrong, message in (
        (dict(prediction="y"), "'y' can't be both the label and the prediction"),
        (dict(proba="y"), "'y' can't be both the label and a probability"),
        (dict(prediction="p", proba="p"), "Leave out prediction="),
        (dict(proba=["p", "p"]), "'p' can't be both a probability and a probability"),
        (dict(datetime="y"), "'y' can't be both the label and the datetime"),
        (dict(features=["a", "y"]), "'y' is the label, so it can't be a feature too"),
        (dict(prediction="p", features=["a", "p"]), "'p' is the prediction"),
        (dict(features=["a", "b", "a"]), r"more than once: \['a'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            vm.Dataset(df, "y", **wrong)
    vm.Dataset(df, "y", proba=["p", "q"], datetime="when", index="when")  # rows named by their time


def test_two_names_that_read_the_same():
    """The numbers and the page of the one were those of the other, whichever came last."""
    df = pd.DataFrame({1: [None] * 200, "1": range(200), "t": range(200)})
    for order in ([1, "1", "t"], ["1", 1, "t"]):
        with pytest.raises(ValueError, match="read the same in a report"):
            vm.Dataset(df[order])
    with pytest.raises(ValueError, match='The names 1 and "1" read the same'):
        vm.Dataset(df, 1, features=["1", "t"])
    # A column that has no part in it doesn't matter.
    res = vm.MissingValues().run(vm.Dataset(df, features=["1", "t"]))
    assert res.metrics["missing.1"] == 0 and res.status == "pass"


def test_the_wrong_way_round_gets_a_warning():
    train, test = ds(frame(seed=1), name="Train"), ds(frame(seed=2), name="test.csv")
    with pytest.warns(UserWarning, match=r"run\(test, train\)"):
        vm.split_suite().run(train, test)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vm.split_suite().run(test, train)


def test_how_a_number_is_stored_makes_no_difference():
    """A database sends Decimal, and a table with None in place of gaps holds Python objects."""
    df, before = frame01(800, seed=1), frame01(1500, seed=2)
    df.loc[:19, "a"], df.loc[20:119, "b"] = 900.0, -999.0

    def found(change):
        sides = (ds(d.assign(**{c: change(d[c]) for c in ("a", "b")})) for d in (df, before))
        rep = vm.full_suite().run(*sides)
        return {r.id: (r.status, r.summary) for r in rep.results}

    plain = found(lambda s: s)
    assert plain["OutOfRange"][0] == "fail" and plain["HiddenMissing"][0] == "warn"
    assert found(lambda s: s.astype(object)) == plain
    assert found(lambda s: s.map(lambda v: Decimal(repr(v)))) == plain


def test_a_label_from_a_database_can_be_an_amount():
    df = frame01(600).assign(y=lambda d: d["a"].map(lambda v: Decimal(f"{v:.2f}")))
    rep = vm.integrity_suite().run(ds(df))
    assert rep.meta["task"] == "regression" and rep.counts["error"] == 0


def test_a_model_gets_the_table_as_you_gave_it():
    seen = set()

    class Asks:
        classes_ = np.array([0, 1])

        def predict(self, X):
            seen.add((X["c"].dtype, X["d"].dtype, type(X["d"].iloc[0])))
            return (X["a"] > 0).astype(int)

    df = frame01(300).assign(c=lambda d: d["c"].astype("category"), d=[Decimal("1.5")] * 300)
    models = vm.ModelComparison({"one": Asks(), "two": Asks()})
    rep = (vm.performance_suite() + models).run(ds(df), ds(df), Asks())
    assert rep.counts["error"] == 0 and rep["FeatureImportance"].status == "info"
    assert seen == {(df["c"].dtype, np.dtype(object), Decimal)}

    def cost(true, said, rows):
        assert isinstance(rows["d"].iloc[0], Decimal) and rows["c"].dtype == df["c"].dtype
        return (true != said) * rows["d"].astype(float)

    assert vm.GroupFairness("c", cost=cost).run(ds(df), model=Asks()).status != "error"


def rare_types(n=300, seed=0):
    """What pandas can hold beside numbers, texts and dates."""
    rng = np.random.default_rng(seed)
    number, few, k = rng.normal(size=n), rng.integers(0, 3, n), np.arange(n)
    df = frame(n, seed).assign(note=[" ".join(["a longer text"] * 5) + f" {i}" for i in k])
    columns = {
        "sparse": pd.arrays.SparseArray(np.where(few > 0, 0.0, 1.5)),
        "complex": number + 1j,
        "half": number.astype("float16"),
        "byte": rng.integers(-128, 127, n).astype("int8"),
        "bytes": np.array([b"ab", b"\xff", b""], dtype=object)[few],
        "span": pd.to_timedelta(rng.integers(0, 9999, n), unit="s"),
        "period": pd.period_range("2026-01-01", periods=n),
        "interval": pd.arrays.IntervalArray.from_breaks(np.arange(n + 1)),
        "level": pd.Categorical.from_codes(few, ["low", "mid", "high"], ordered=True),
        "clock": [pd.Timestamp(2026, 1, 1, h).time() for h in rng.integers(0, 23, n)],
        "set": [{int(i)} for i in few],
        "array": [np.array([i, 1]) for i in few],
        "object": [object() for _ in k],
    }
    return df.assign(p=df["y"], **columns)


@pytest.mark.filterwarnings("ignore:Casting complex")
@pytest.mark.parametrize("levels", [1, 2])
def test_columns_of_a_rare_type_stop_nothing(levels):
    """levels: of the names of the columns, which are two after a pivot"""
    sides, name = [rare_types(seed=seed) for seed in (1, 2)], str
    if levels == 2:

        def name(c):
            return ("all", c)

        for df in sides:
            df.columns = pd.MultiIndex.from_tuples(map(name, df))
    roles = dict(prediction=name("p"), cat_features=[name("byte")])
    data = [vm.Dataset(df, name("y"), **roles) for df in sides]
    suite = vm.full_suite() + vm.GroupFairness(name("level")) + vm.CorrelationChange()
    rep = suite.run(*data)
    assert rep.counts["error"] == 0, rep
    assert rep["CorrelationChange"].status != "skip" and name("level") in data[0].features
    assert rep.to_html() and rep.to_json()


@pytest.mark.parametrize("side", ["current", "reference"])
def test_one_gap_in_a_column_of_zeros_and_ones_changes_nothing(side):
    sides = {
        k: frame01(800, seed=i).assign(k=lambda d: (d["b"] > 0).astype(int))
        for i, k in enumerate(("current", "reference"))
    }
    before = vm.full_suite().run(*map(ds, sides.values()))
    sides[side].loc[3, "k"] = None
    after = vm.full_suite().run(*map(ds, sides.values()))
    assert [r.status for r in after.results] == [r.status for r in before.results], after


def test_true_and_one_are_the_same_on_two_sides():
    """An older pandas writes 0 and 1 for the columns that a newer one fills with True and False."""
    df, before = (
        frame01(800, seed=seed).assign(k=lambda d: (d["b"] > 0).astype(int), p=lambda d: d["y"])
        for seed in (1, 2)
    )
    df.loc[:99, ["a", "b", "c", "k"]] = before.loc[:99, ["a", "b", "c", "k"]]
    suite = vm.full_suite() + vm.GroupBy(vm.ClassificationQuality(), "k")

    def found(**types):
        rep = suite.run(ds(df.astype(types), prediction="p"), ds(before, prediction="p"))
        assert "rarest class" in rep["ClassBalance"].summary  # it names the class as you write it
        return {r.key: (r.status, r.summary) for r in rep.results if r.id != "ClassBalance"}

    plain = found()
    assert plain["RowOverlap"] == (
        "fail",
        "100 rows appear on both sides, comparing features only.",
    )
    assert plain["NewCategories"][0] == plain["NewLabels"][0] == "pass"
    assert found(k=bool) == found(k="boolean") == plain
    assert found(y=bool) == found(y=bool, p=bool) == plain
    assert found(a="float32") == plain


def test_a_data_check_does_not_look_at_how_the_reference_is_stored():
    df = pd.DataFrame({"when": 1.7e9 + np.arange(300.0), "ok": [True, False, True] * 100})
    alone = vm.integrity_suite().run(df)
    coarse = df.astype({"when": "float32", "ok": int})  # it can't tell seconds apart
    beside = vm.full_suite().run(df, coarse)
    for r in alone.results:
        assert beside[r.key].summary == r.summary


def test_a_kind_can_be_chosen_on_either_side():
    df = frame01(600).assign(code=lambda d: np.arange(600) % 9, note="a b")

    def kinds(now, old):
        rep = vm.drift_suite().run(ds(df, **now), ds(df, **old))
        return {c: rep.features[c]["kind"] for c in ("code", "note")}

    chosen, none = dict(cat_features=["code"], text_features=["note"]), {}
    assert kinds(none, none) == {"code": "num", "note": "cat"}
    assert kinds(chosen, none) == kinds(none, chosen) == {"code": "cat", "note": "text"}
    # When they disagree, the reference decides, as it does for all types.
    assert kinds(chosen, dict(text_features=["code"]))["code"] == "text"


def test_a_column_that_only_counts_the_rows():
    """pandas writes its index into a CSV file, and reads it as a column. In two parts of one table
    it differs, so everything seems to have drifted."""
    df = frame(400)
    whole, name = df.rename_axis("Unnamed: 0").reset_index(), "Unnamed: 0"
    some = whole.sample(frac=1, random_state=0)
    for table in (whole, some):
        with pytest.warns(UserWarning, match="'Unnamed: 0' only counts the rows"):
            doubts = vm.split_suite().run(ds(table[:200]), ds(table[200:])).meta["doubts"]
        assert len(doubts) == 1 and f'df.drop(columns="{name}")' in doubts[0]
    fine = [df, df.assign(day=np.arange(400) // 2), df.assign(k=range(5, 405)), whole.head(30)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not any(vm.integrity_suite().run(ds(d)).meta["doubts"] for d in fine)
        vm.integrity_suite().run(ds(whole, index=name))


def test_a_role_that_only_one_dataset_knows():
    """The other one would take the column for a feature, and skip most checks without a word."""
    df = frame(400).assign(when=pd.date_range("2024-01-01", periods=400))
    label = ds(df).label
    df["pred"] = df[label]
    known = vm.Dataset(df, label=label, prediction="pred", datetime="when")
    want = f'Add label="{label}", prediction="pred", datetime="when" to its'
    for sides, one in (((df, known), "reference"), ((known, df), "current")):
        with pytest.warns(UserWarning, match="doesn't say so"):
            said = vm.drift_suite().run(*sides).meta["doubts"]
        assert len(said) == 1 and want in said[0] and f"In the {one} data" in said[0]

    split = {"no": "p_no", "yes": "p_yes"}
    df = df.assign(p_no=0.4, p_yes=0.6)
    for proba in (split, "p_yes"):
        known = vm.Dataset(df, label=label, proba=proba, datetime="when")
        with pytest.warns(UserWarning, match=re.escape(f"proba={source(proba)} to its")):
            vm.split_suite().run(vm.Dataset(df, label=label, datetime="when"), known)
    known = vm.Dataset(df, label=label, prediction="pred", datetime="when")

    # Without the predictions, what a monitor says would be about the data only.
    later = vm.Dataset(df.drop(columns="pred"), label=label, datetime="when")
    with pytest.warns(UserWarning, match="current data has none"):
        vm.performance_suite().run(later, known)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vm.integrity_suite().run(known, known)
        vm.drift_suite().run(later.with_df(later.df.drop(columns=label)).df, later.df)


@pytest.mark.parametrize("fill", [0.0, np.nan])
def test_sparse_missing_counts_match_dense_columns(fill):
    def data(n, sparse):
        values = np.r_[np.full(n, np.nan), np.zeros(100 - n)]
        x = pd.arrays.SparseArray(values, fill_value=fill) if sparse else values
        return pd.DataFrame({"x": x, "y": range(100)})

    for check, key in [(vm.MissingValues(), "max_missing"), (vm.NewMissingValues(), "max_rise")]:
        dense = check.run(data(60, False), data(0, False))
        sparse = check.run(data(60, True), data(0, True))
        assert sparse.metrics == dense.metrics
        assert sparse.metrics[key] == 0.6
        assert sparse.status == dense.status == "fail"
    assert vm.MissingValues().run(data(60, True)).metrics["rows_with_missing"] == 0.6
    only = data(60, True)[["x"]]  # pandas 2 can't subtract the shares of these
    assert vm.NewMissingValues().run(only, data(0, True)[["x"]]).status == "fail"
