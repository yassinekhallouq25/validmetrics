import pytest
from sklearn.linear_model import LogisticRegression

from samples import frame01

try:
    from hypothesis import HealthCheck, settings
except ImportError:  # its tests are skipped then
    pass
else:
    patient = settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
    settings.register_profile("usual", patient, max_examples=25, derandomize=True)
    settings.register_profile("thorough", patient, max_examples=1000)
    settings.load_profile("usual")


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
