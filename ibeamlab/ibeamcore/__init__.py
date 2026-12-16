"""Shared experiment descriptions, simulation contracts, and spectrum processing."""

from typing import TYPE_CHECKING

from .exceptions import (
    IBeamLabError, ValidationError, ConfigurationError, NativeExtensionError, SimulationError,
    SimnraUnavailableError, DatasetError, ModelPackageError, InferenceError, DataReadError,
    FitError,
)
from .sample import (
    natural_isotopes, isotope_data, Geometry, Isotope, Species, Layer, Sample, Beam, Detector,
    Acquisition, Measurement, ExperimentalSetup, Experiment,
)
from .simulation import (
    Spectrum, SimulationFailure, SimulationResult, Simulator, DummySimulator,
)
from .parameters import (
    ParameterSpec, Parameter, ParameterTarget, vary,
)
from .processing import (
    rebin, apply_pileup, remove_pileup,
)
from .io import (
    MeasuredSpectrum, MeasuredData, read_spectrum, register_spectrum_reader, TimeField,
    SpectrumParser, ImportedSpectrum, read_instrument_spectrum,
)

__all__ = [
    "IBeamLabError", "ValidationError", "ConfigurationError", "NativeExtensionError",
    "SimulationError", "SimnraUnavailableError", "DatasetError", "ModelPackageError",
    "InferenceError", "DataReadError", "FitError", "natural_isotopes", "isotope_data",
    "Geometry", "Isotope", "Species", "Layer", "Sample", "Beam", "Detector", "Acquisition",
    "Measurement", "ExperimentalSetup", "Experiment", "Spectrum", "SimulationFailure",
    "SimulationResult", "Simulator", "DummySimulator", "ParameterSpec", "Parameter",
    "ParameterTarget", "vary", "rebin", "apply_pileup", "remove_pileup", "MeasuredSpectrum",
    "MeasuredData", "read_spectrum", "register_spectrum_reader", "TimeField", "SpectrumParser",
    "ImportedSpectrum", "read_instrument_spectrum",
]

if TYPE_CHECKING:
    from ..native import (
        BeamEnergy as BeamEnergy,
        BeamSpread as BeamSpread,
        CalibrationLinear as CalibrationLinear,
        CalibrationOffset as CalibrationOffset,
        CalibrationQuadratic as CalibrationQuadratic,
        DetectorResolution as DetectorResolution,
        ExitAngle as ExitAngle,
        IncidenceAngle as IncidenceAngle,
        LayerThickness as LayerThickness,
        ParameterBounds as ParameterBounds,
        ParticlesSr as ParticlesSr,
        PileupWorkspace as PileupWorkspace,
        ScatteringAngle as ScatteringAngle,
        SpeciesConcentration as SpeciesConcentration,
    )

_NATIVE_TYPES = {
    "BeamEnergy",
    "BeamSpread",
    "CalibrationLinear",
    "CalibrationOffset",
    "CalibrationQuadratic",
    "DetectorResolution",
    "ExitAngle",
    "IncidenceAngle",
    "LayerThickness",
    "ParameterBounds",
    "ParticlesSr",
    "PileupWorkspace",
    "ScatteringAngle",
    "SpeciesConcentration",
}


def __getattr__(name: str):
    if name not in _NATIVE_TYPES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .._engine import engine

    value = getattr(engine(), name)
    globals()[name] = value
    return value


__all__ += sorted(_NATIVE_TYPES)
