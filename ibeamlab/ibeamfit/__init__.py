"""Inverse fitting, profile models, and analysis workflows."""

from .fitting import (
    FitProblem, FitObjective, FitResult, ArealDensity, Composition, TiedParameter, Region,
    SpectrumSelection, fit, LinkedParameter, ProfileParameter, LayerProperty,
)
from .profiles import (
    ProfileFunction, ProfileLayer, ProfileModel, Discretizer, constant, polynomial,
    erf_polynomial,
)
from .analysis import (
    CompositePredictor, AnalysisTask, AnalysisOutcome, AnalysisExecutor,
)
from .io import (
    write_fit_result,
)

__all__ = [
    "FitProblem", "FitObjective", "FitResult", "ArealDensity", "Composition", "TiedParameter",
    "Region", "SpectrumSelection", "fit", "LinkedParameter", "ProfileParameter",
    "LayerProperty", "ProfileFunction", "ProfileLayer", "ProfileModel", "Discretizer",
    "constant", "polynomial", "erf_polynomial", "CompositePredictor", "AnalysisTask",
    "AnalysisOutcome", "AnalysisExecutor", "write_fit_result",
]
