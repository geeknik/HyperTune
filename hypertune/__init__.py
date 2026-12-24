"""HyperTune package exports with lazy imports."""

from typing import Any

# These names are resolved by __getattr__ to keep imports lazy.
__all__ = ["HyperTune", "Database", "HyperPredictor"]  # pylint: disable=undefined-all-variable


def __getattr__(name: str) -> Any:
    if name == "HyperTune":
        from .core import HyperTune

        return HyperTune
    if name == "Database":
        from .database import Database

        return Database
    if name == "HyperPredictor":
        from .predictor import HyperPredictor

        return HyperPredictor
    raise AttributeError(f"module 'hypertune' has no attribute '{name}'")
