"""Smoke test run with python -I against an installed wheel, outside source imports."""
from dataclasses import replace
from pathlib import Path
from importlib.resources import files
import gc
import sys
import tempfile
import numpy as np
import ibeamlab as ibl
from ibeamlab import ibeamai, ibeamcore, ibeamfit, ibeamsim

root = Path(__file__).resolve().parents[3]
assert Path(ibl.__file__).resolve().parent != root / "ibeamlab", "source package masked the wheel"
assert "torch" not in sys.modules
assert ibeamcore.Experiment.__module__ == "ibeamlab.ibeamcore.sample"
assert ibeamsim.SimnraSimulator.__module__ == "ibeamlab.ibeamsim.simnra"
assert ibeamai.ForwardModel.__module__ == "ibeamlab.ibeamai.models"
assert ibeamfit.FitObjective.__module__ == "ibeamlab.ibeamfit.fitting"
assert not hasattr(ibl, "Experiment")
assert not hasattr(ibl, "ForwardModel")
assert files("ibeamlab").joinpath("native.pyi").is_file(), "native metadata types missing from wheel"
x = ibl.ibeamcore.Experiment(ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, {"Si": 1})]),
    ibl.ibeamcore.ExperimentalSetup([ibl.ibeamcore.Measurement("RBS", ibl.ibeamcore.Beam("H", 2000))]))
result = ibl.ibeamcore.DummySimulator(4).simulate(x)
counts = result["RBS"].counts
expected = counts.copy()
del result
gc.collect()
np.testing.assert_array_equal(counts, expected)
assert not counts.flags.writeable
with tempfile.TemporaryDirectory() as tmp:
    plan = ibl.ibeamai.GenerationPlan(x, [ibl.ibeamcore.vary.layer_thickness(layer=0, bounds=(50, 150))])
    rows = plan.sample_uniform(3, seed=42)
    path = Path(tmp) / "data"
    plan.generate(rows, ibl.ibeamcore.DummySimulator(4), path)
    dataset = ibl.ibeamai.open_dataset(path)
    np.testing.assert_array_equal(dataset.parameters, rows)
    assert dataset.spectra("RBS").shape == (3, 4)
    metadata = ibl.ibeamai.ModelMetadata(ibl.ibeamai.ForwardModelMetadata(x.setup,
        ibl.ibeamai.ParameterInputSchema(x.sample, plan.parameters),
        ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 4)])))
    package = ibl.ibeamai.Package.from_onnx(root / "native/ibeamai/tests/fixtures/forward.onnx", metadata)
    package.write(Path(tmp) / "forward.ibm")
    loaded = ibl.ibeamai.Package.open(Path(tmp) / "forward.ibm")
    assert loaded.metadata.model.reference_setup == x.setup
    expected_sample = ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(layer.thickness, [
        replace(species, isotopes=species.isotopes or ibl.ibeamcore.natural_isotopes(species.element))
        for species in layer.species], roughness=layer.roughness,
        porosity_fraction=layer.porosity_fraction, pore_diameter=layer.pore_diameter)
        for layer in x.sample.layers])
    assert loaded.metadata.model.input_preparation.reference_sample == expected_sample
    if "--onnx" in sys.argv:
        predicted = ibl.ibeamai.ForwardModel(loaded).predict(x)
        np.testing.assert_allclose(predicted["RBS"].counts, [100, 200, 300, 400])
print(f"Installed package verified: {ibl.__file__}")

# Physical fitting is available in wheels without importing optional ML training.
objective = ibl.ibeamfit.FitObjective(ibl.ibeamfit.FitProblem(
    ibl.ibeamcore.MeasuredData(x.setup, [ibl.ibeamcore.MeasuredSpectrum("RBS", expected)]), x.sample,
    [ibl.ibeamcore.vary.layer_thickness(layer=0, bounds=(50, 150))], ibl.ibeamcore.DummySimulator(4)))
np.testing.assert_array_equal(objective.evaluate_batch([[100.]]), [0.])
assert ibl.ibeamfit.fit(objective, max_evaluations=1).cost == 0
assert "torch" not in sys.modules
