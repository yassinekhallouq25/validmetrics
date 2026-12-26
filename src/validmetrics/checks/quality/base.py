"""What the checks on the quality of the data build on."""

from __future__ import annotations

from ...core import Check
from ...data import Dataset

FEW = 10  # values at most in a column of categories, such as the codes 1, 2, 3 and A


class DataCheck(Check):
    """About one dataset on its own, such as raw data before it is split."""

    group = "Data quality"
    compares = False


def with_role(check: Check, ds: Dataset, *roles: str) -> list:
    """The columns with these roles, such as "label", for a check that looks at more than the
    features. Those that ``only`` or ``ignore`` leave out are not among them."""
    columns = [getattr(ds, role) for role in roles]
    return [c for c in columns if c is not None and check._looks_at(c)]
