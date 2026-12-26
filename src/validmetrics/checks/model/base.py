"""What every check on the model builds on."""

from __future__ import annotations

from ...core import Check


class ModelCheck(Check):
    """About the answers of a model, or about the model itself."""

    group = "Model"
