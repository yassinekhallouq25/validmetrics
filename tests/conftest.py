import pytest
from sklearn.linear_model import LogisticRegression

from samples import frame01


@pytest.fixture(scope="module")
def model():
    """A model trained on a and b. It ignores any other column it is given."""
    df = frame01(seed=2)
    m = LogisticRegression().fit(df[["a", "b"]].to_numpy(), df["y"])

    class Wrapped:
        classes_ = m.classes_
        predict = staticmethod(lambda X: m.predict(X[["a", "b"]].to_numpy()))
        predict_proba = staticmethod(lambda X: m.predict_proba(X[["a", "b"]].to_numpy()))

    return Wrapped()
