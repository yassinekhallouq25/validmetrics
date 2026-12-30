"""The settings of a model, without what nobody else should see."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import validmetrics as vm
from validmetrics.calc.settings import described, is_secret
from validmetrics.monitoring.usual import settings_of

MARK = "DUMMY-MARKER"


@pytest.mark.parametrize(
    "name",
    "api_key apiKey API-KEY openai_api_key password db_passwd pwd secret client_secret token "
    "accessToken hf_token auth credentials private_key aws_secret_access_key connection_string "
    "secretKey accountKey dsn cookie".split(),
)
def test_names_of_secrets(name):
    assert is_secret(name) and described(name, MARK) == "(hidden)"
    assert described(name, {"any": MARK}) == described(name, [MARK]) == "(hidden)"
    assert described(name, None) == "None"


@pytest.mark.parametrize(
    "name,value,text",
    [
        ("max_iter", 77, "77"),
        ("C", np.float64(0.5), repr(np.float64(0.5))),
        ("max_tokens", 100, "100"),
        ("token_pattern", r"\w+", repr(r"\w+")),
        ("penalty", "l2", "'l2'"),
        ("key", "age", "'age'"),
        ("author", "me", "'me'"),
        ("passthrough", True, "True"),
        ("monotone", (1, 0), "(1, 0)"),
        ("one", (1,), "(1,)"),
        ("score", np.mean, "mean"),
        ("weights", {"yes": 2, "no": [1.5]}, "{'yes': 2, 'no': [1.5]}"),
        ("prior", np.zeros((3, 2)), "ndarray of shape (3, 2)"),
        ("inner", LogisticRegression(), "LogisticRegression(...)"),
    ],
)
def test_other_settings_can_be_read(name, value, text):
    assert described(name, value) == text


@pytest.mark.parametrize(
    "value",
    [
        f"postgres://me:{MARK}@host/db",
        f"https://host/x?sig={MARK}",
        f"Bearer {MARK}",
        f"Server=x;Password={MARK}",
        f"sk-{MARK}-0123456789",
    ],
)
def test_secrets_that_have_an_innocent_name(value):
    assert described("url", value) == "(hidden)"


class Inner:
    def __init__(self):
        self.api_key = MARK

    def __repr__(self):
        return f"Inner({MARK})"


class Model:
    def predict(self, X):
        return np.zeros(len(X))

    def get_params(self, deep=False):
        return {
            "api_key": MARK,
            "client": Inner(),
            "options": {"retry": 3, "headers": {"Authorization": MARK}, "deep": [{"token": MARK}]},
            "steps": [("model", Inner()), ("password", MARK)],
            "rows": pd.DataFrame({"name": [MARK]}),
            "depth": 4,
        }


@pytest.mark.parametrize("examples", [True, False])
def test_no_secret_gets_into_a_report(examples, tmp_path):
    suite = vm.Suite("settings", [vm.ModelInfo()])
    rep = suite.run(pd.DataFrame({"x": range(5)}), model=Model(), examples=examples)
    assert rep.counts["error"] == 0
    page = tmp_path / "r.html"
    rep.save_html(page)
    result = rep["ModelInfo"]
    shown = [rep.to_html(), page.read_text(encoding="utf-8"), rep._repr_html_(), rep.to_json()]
    shown += [repr(rep), str(result.data), str(result.blocks), result._repr_html_()]
    assert not any(MARK in text for text in shown)
    rows = {row[1]: row[2] for row in result.blocks[0]["rows"]}
    assert rows["depth"] == "4" and rows["api_key"] == "(hidden)"
    assert rows["options"].startswith("{'retry': 3, 'headers': {'Authorization': (hidden)}")


def test_no_secret_gets_into_the_file_of_a_reference():
    """It keeps the settings of the checks, and a model can be one of them."""
    first, same, other = (
        settings_of(vm.ModelComparison({"a": LogisticRegression(C=c), "b": Inner()}))
        for c in (1, 1, 2)
    )
    models = {"a": Inner(), "b": LogisticRegression()}
    Inner.predict = Model.predict
    try:
        assert MARK not in str(settings_of(vm.ModelComparison(models)))
    finally:
        del Inner.predict
    assert MARK not in str(first) and first == same != other
