"""Export fitting results to scientific CSV tables."""
from pathlib import Path

from .._engine import engine


def write_fit_result(path, result, *, provenance=""):
    """Write scientific CSV tables into a new directory, refusing overwrite."""
    engine().write_fit_result(Path(path), result._core, provenance)
