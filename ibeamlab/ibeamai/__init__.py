"""Surrogate datasets, model packages, training helpers, and inference."""

from typing import TYPE_CHECKING

from .generation import (
    FailurePolicy, GenerationPlan, GenerationSummary, generate,
)
from .datasets import (
    Dataset, DatasetMetadata, DatasetRecord, open_dataset,
)
from .metadata import (
    ElementComposition, ForwardModelMetadata, InverseModelMetadata, ModelMetadata,
    ParameterInputSchema, LayerInputSchema, TensorTransform, TensorPipeline, SpectrumOperation,
    SpectrumPipeline, SpectrumTransforms,
)
from .package import (
    Package,
)
from .models import (
    Model, ForwardModel, InverseInput, InverseModel, InversePrediction, load_model,
)
from .inference import (
    InferenceOptions, available_execution_providers,
)
from .export import (
    export_package,
)
from .training import (
    TrainingHistory,
)

__all__ = [
    "FailurePolicy", "GenerationPlan", "GenerationSummary", "generate", "Dataset",
    "DatasetMetadata", "DatasetRecord", "open_dataset", "ElementComposition",
    "ForwardModelMetadata", "InverseModelMetadata", "ModelMetadata", "ParameterInputSchema",
    "LayerInputSchema", "TensorTransform", "TensorPipeline", "SpectrumOperation",
    "SpectrumPipeline", "SpectrumTransforms", "Package", "Model", "ForwardModel",
    "InverseInput", "InverseModel", "InversePrediction", "load_model", "InferenceOptions",
    "available_execution_providers", "export_package", "TrainingHistory",
]

if TYPE_CHECKING:
    from ..native import (
        AcquisitionSource as AcquisitionSource,
        CustomTransform as CustomTransform,
        Direction as Direction,
        EdpSchema as EdpSchema,
        ExposureScale as ExposureScale,
        Log1p as Log1p,
        MinMaxScale as MinMaxScale,
        MultiplyScale as MultiplyScale,
        Pileup as Pileup,
        PredictionDomain as PredictionDomain,
        Rebin as Rebin,
        RemovePileup as RemovePileup,
        SpectraSchema as SpectraSchema,
        SpectrumProcessing as SpectrumProcessing,
        SpectrumSpec as SpectrumSpec,
        SpectrumState as SpectrumState,
        SpectrumTransform as SpectrumTransform,
        StandardScale as StandardScale,
        TransformDirection as TransformDirection,
        TransformLocation as TransformLocation,
        TransformPipeline as TransformPipeline,
    )

_NATIVE_TYPES = {
    "AcquisitionSource",
    "CustomTransform",
    "Direction",
    "EdpSchema",
    "ExposureScale",
    "Log1p",
    "MinMaxScale",
    "MultiplyScale",
    "Pileup",
    "PredictionDomain",
    "Rebin",
    "RemovePileup",
    "SpectraSchema",
    "SpectrumProcessing",
    "SpectrumSpec",
    "SpectrumState",
    "SpectrumTransform",
    "StandardScale",
    "TransformDirection",
    "TransformLocation",
    "TransformPipeline",
}


def __getattr__(name: str):
    if name not in _NATIVE_TYPES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .._engine import engine

    value = getattr(engine(), name)
    globals()[name] = value
    return value


__all__ += sorted(_NATIVE_TYPES)
