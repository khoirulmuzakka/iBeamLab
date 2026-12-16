"""Static API contract: run mypy with --warn-unused-ignores.

Expected errors below must remain errors; unused ignores detect weakened types.
Functions are never executed and need no compiled extension.
"""
import ibeamlab as ibl
from ibeamlab import native


def valid_metadata(setup: ibl.ibeamcore.ExperimentalSetup) -> ibl.ibeamai.ModelMetadata:
    geometry = ibl.ibeamcore.Geometry(incidence_angle=0, exit_angle=15, scattering_angle=165)
    detector = ibl.ibeamcore.Detector(geometry=geometry)
    angle = ibl.ibeamcore.ParameterSpec("theta", ibl.ibeamcore.ScatteringAngle("RBS"), "degree")
    operations: ibl.ibeamai.TensorPipeline = [ibl.ibeamai.MultiplyScale([1e-4])]
    inputs = ibl.ibeamai.LayerInputSchema(["Si", "O"], [
        ibl.ibeamai.ElementComposition("Si", (ibl.ibeamcore.Isotope(28, 0.9), ibl.ibeamcore.Isotope(29, 0.1)))])
    outputs = ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 5000)])
    forward = ibl.ibeamai.ForwardModelMetadata(setup, inputs, outputs,
        input_transform=ibl.ibeamai.TransformPipeline(operations),
        output_transform=[ibl.ibeamai.SpectrumTransform("RBS", ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([.01])],
            direction=ibl.ibeamai.TransformDirection.INVERSE))],
        output_preparation=[ibl.ibeamai.SpectrumProcessing("RBS", [ibl.ibeamai.Rebin()])])
    return ibl.ibeamai.ModelMetadata(forward)


def native_interoperability(setup: native.ExperimentalSetup, sample: native.Sample) -> ibl.ibeamai.ModelMetadata:
    parameters = [ibl.ibeamcore.ParameterSpec("thickness", ibl.ibeamcore.LayerThickness(0))]
    inputs = ibl.ibeamai.ParameterInputSchema(sample, parameters)
    return ibl.ibeamai.ModelMetadata(ibl.ibeamai.ForwardModelMetadata(setup, inputs,
        native.SpectraSchema([native.SpectrumSpec("RBS", 5000)])))


def invalid_metadata(setup: ibl.ibeamcore.ExperimentalSetup) -> None:
    ibl.ibeamcore.ParameterSpec("bad", "thickness")  # type: ignore[arg-type]
    ibl.ibeamai.LayerInputSchema([123])  # type: ignore[list-item]
    ibl.ibeamcore.Isotope("Si")  # type: ignore[arg-type]
    ibl.ibeamai.LayerInputSchema(["Si"], ["natural"])  # type: ignore[list-item]
    ibl.ibeamai.EdpSchema(["Si"], "8")  # type: ignore[arg-type]
    ibl.ibeamai.ForwardModelMetadata(setup, 123, ibl.ibeamai.SpectraSchema())  # type: ignore[arg-type]
    ibl.ibeamai.ForwardModelMetadata(setup, ibl.ibeamai.LayerInputSchema(["Si"]), ibl.ibeamai.SpectraSchema(),
        output_preparation=[ibl.ibeamai.MultiplyScale([1])])  # type: ignore[list-item]


def inference_options() -> ibl.ibeamai.InferenceOptions:
    ibl.ibeamai.InferenceOptions(execution_provider="invalid")  # type: ignore[arg-type]
    return ibl.ibeamai.InferenceOptions(execution_provider="cuda", device_id=0)
