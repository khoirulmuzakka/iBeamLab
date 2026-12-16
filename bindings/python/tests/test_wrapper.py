"""Tests of the Python-facing package against the current C++ execution engine."""
from dataclasses import replace
from pathlib import Path
import gc
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
ONNX = os.environ.get("IBEAMLAB_TEST_ONNX", "OFF") == "ON"
if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
    ONNX = sys.argv.pop(1) == "ON"
elif os.environ.get("IBEAMLAB_EXTENSION_DIR"):
    sys.path.insert(0, os.environ["IBEAMLAB_EXTENSION_DIR"])

import ibeamlab as ibl
from ibeamlab._engine import engine
from ibeamlab.ibeamcore.sample import experiment_from_core
try:
    core = engine()
except ibl.ibeamcore.NativeExtensionError:
    core = None


def experiment():
    return ibl.ibeamcore.Experiment(ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, {"Si": .5, "O": .5})]),
        ibl.ibeamcore.ExperimentalSetup([
            ibl.ibeamcore.Measurement("RBS", ibl.ibeamcore.Beam("H", 2000), acquisition=ibl.ibeamcore.Acquisition(1000, 10, 8)),
            ibl.ibeamcore.Measurement("NRA", ibl.ibeamcore.Beam("H", 3000), acquisition=ibl.ibeamcore.Acquisition(2000, 10, 8)),
        ]))


class DomainTests(unittest.TestCase):
    @unittest.skipUnless(core is not None, "compiled extension required")
    def test_metadata_conversion_errors_include_field_paths(self):
        with self.assertRaisesRegex(ibl.ibeamcore.ValidationError, r"ForwardModelMetadata.input_transform"):
            ibl.ibeamai.ForwardModelMetadata(experiment().setup, ibl.ibeamai.LayerInputSchema(["Si"]),
                ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 4)]), input_transform=123).to_core()
        with self.assertRaisesRegex(ibl.ibeamcore.ValidationError, r"ForwardModelMetadata.input"):
            ibl.ibeamai.ForwardModelMetadata(experiment().setup, 123,
                ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 4)])).to_core()
        with self.assertRaisesRegex(ibl.ibeamcore.ValidationError, r"ParameterSpec.target"):
            ibl.ibeamcore.ParameterSpec("bad", 123).to_core()
        with self.assertRaisesRegex(ibl.ibeamcore.ValidationError, r"ParameterSpec.unit"):
            ibl.ibeamcore.ParameterSpec("bad", ibl.ibeamcore.LayerThickness(0), 123).to_core()
        invalid = ibl.ibeamai.ModelMetadata(ibl.ibeamai.InverseModelMetadata(experiment().setup, ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec('RBS', 4), ibl.ibeamai.SpectrumSpec('NRA', 3)]), ibl.ibeamai.EdpSchema(['Si'], 0)))
        with self.assertRaisesRegex(ibl.ibeamcore.ValidationError, r"ModelMetadata:.*layers"):
            invalid.validate()

    def test_measurements_and_validation(self):
        x = experiment()
        self.assertEqual([m.beam.energy for m in x.setup.measurements], [2000, 3000])
        for make in [lambda: ibl.ibeamcore.Beam("H", 0), lambda: ibl.ibeamcore.Layer(10, {"Si": .4}),
                     lambda: ibl.ibeamcore.Detector(calibration_offset=float("nan")),
                     lambda: ibl.ibeamcore.Acquisition(real_time=-1),
                     lambda: ibl.ibeamcore.ExperimentalSetup([x.setup.measurements[0]] * 2)]:
            with self.assertRaises(ibl.ibeamcore.ValidationError):
                make()

    def test_import_is_lazy(self):
        code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import ibeamlab; "
                "from ibeamlab import ibeamcore, ibeamsim, ibeamai, ibeamfit; "
                "assert 'torch' not in sys.modules; assert '_ibeamlab' not in sys.modules; "
                "assert 'ibeamlab._ibeamlab' not in sys.modules; "
                "assert not hasattr(ibeamlab, 'Experiment'); "
                "assert not hasattr(ibeamlab, 'SimnraSimulator'); "
                "assert not hasattr(ibeamlab, 'ForwardModel'); "
                "assert not hasattr(ibeamlab, 'FitObjective'); "
                "ibeamcore.Beam('H', 2000)")
        subprocess.run([sys.executable, "-I", "-c", code], check=True)

    def test_numpy_spectrum_and_duplicate_labels(self):
        array = np.ones(4, dtype=np.float64)
        spectrum = ibl.ibeamcore.Spectrum("RBS", array)
        self.assertIs(spectrum.counts, array)
        self.assertEqual(ibl.ibeamcore.Spectrum("NRA", [1, 2]).counts.dtype, np.float64)
        with self.assertRaises(ibl.ibeamcore.ValidationError):
            ibl.ibeamcore.SimulationResult([spectrum, spectrum])
        with self.assertRaises(ibl.ibeamcore.ValidationError):
            ibl.ibeamcore.Spectrum("RBS", [float("nan")])


@unittest.skipIf(core is None, "compiled extension unavailable")
class EngineTests(unittest.TestCase):
    def test_roundtrip_and_cached_materialization(self):
        x = experiment()
        self.assertEqual(experiment_from_core(x.to_core()), x)
        self.assertIs(x.to_core(), x.to_core())
        other = replace(x, sample=ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(150, {"Si": 1})]))
        self.assertIsNot(other.to_core(), x.to_core())
        self.assertEqual(core.read_parameter(other.to_core(), ibl.ibeamcore.LayerThickness(0)), 150)

    def test_processing_reuses_outputs(self):
        values = np.array([1., 2., 3., 4.])
        edges = np.arange(5, dtype=np.float64)
        output = np.empty(4)
        self.assertIs(ibl.ibeamcore.rebin(values, edges, edges, output=output), output)
        np.testing.assert_array_equal(output, values)
        with self.assertRaises(ValueError):
            ibl.ibeamcore.rebin(values, edges, edges, output=np.empty(4, dtype=np.float32))
        piled = ibl.ibeamcore.apply_pileup(values, real_time=10, live_time=8, tau=.001,
                                 workspace=ibl.ibeamcore.PileupWorkspace())
        restored = ibl.ibeamcore.remove_pileup(piled, real_time=10, live_time=8, tau=.001)
        np.testing.assert_allclose(restored, values, rtol=1e-6)

    def test_result_array_ownership(self):
        result = ibl.ibeamcore.DummySimulator(4).simulate(experiment())
        counts = result["RBS"].counts
        expected = counts.copy()
        self.assertFalse(counts.flags.writeable)
        self.assertIsNotNone(counts.base)
        del result
        gc.collect()
        np.testing.assert_array_equal(counts, expected)
        with self.assertRaises(ValueError):
            counts[0] = 0

    def test_generation_and_independent_dataset_cursors(self):
        plan = ibl.ibeamai.GenerationPlan(experiment(), [ibl.ibeamcore.vary.layer_thickness(layer=0, bounds=(50, 150))])
        rows = plan.sample_uniform(3, seed=42)
        np.testing.assert_array_equal(rows, plan.sample_uniform(3, seed=42))
        sim = ibl.ibeamcore.DummySimulator(4)
        self.assertEqual(sim.simulate(experiment())["NRA"].counts.shape, (4,))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset"
            summary = plan.generate(rows, sim, path, records_per_shard=1)
            self.assertEqual(summary.accepted, 3)
            dataset = ibl.ibeamai.open_dataset(path)
            self.assertEqual(len(dataset), 3)
            self.assertEqual(dataset.metadata.parameter_names, ("layer_0_thickness",))
            np.testing.assert_array_equal(dataset.parameters, rows)
            self.assertEqual(dataset.spectra("NRA").shape, (3, 4))
            first, second = iter(dataset), iter(dataset)
            self.assertEqual(next(first).sample_index, next(second).sample_index)
            self.assertEqual([len(b) for b in dataset.iter_batches(2)], [2, 1])
            with self.assertRaises(ibl.ibeamcore.DatasetError):
                plan.generate(rows, sim, path)
            bad = np.array([[100.], [-1.], [120.]])
            summary = plan.generate(bad, sim, Path(tmp) / "failed", failure_policy=ibl.ibeamai.FailurePolicy.RECORD)
            self.assertEqual((summary.accepted, summary.failed), (2, 1))
            failed = ibl.ibeamai.Dataset(Path(tmp) / "failed")
            self.assertEqual((len(failed), len(failed.failures)), (3, 1))
            self.assertEqual(failed.parameters.shape, (2, 1))
            sim.reset_stop()
            summary = plan.generate(rows, sim, Path(tmp) / "cancelled",
                progress=lambda done, total: sim.request_stop() if done == 1 else None)
            self.assertTrue(summary.cancelled)
            with self.assertRaises(ibl.ibeamcore.DatasetError):
                ibl.ibeamai.Dataset(Path(tmp) / "cancelled")


@unittest.skipUnless(core is not None and ONNX, "ONNX-enabled extension required")
class ModelTests(unittest.TestCase):
    def test_multidetector_packages_and_inference(self):
        x = experiment()
        schema = ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 4), ibl.ibeamai.SpectrumSpec("NRA", 3)])
        forward = ibl.ibeamai.ForwardModelMetadata(x.setup, ibl.ibeamai.ParameterInputSchema(x.sample, [ibl.ibeamcore.ParameterSpec('thickness', ibl.ibeamcore.LayerThickness(0))]), schema, output_preparation=[ibl.ibeamai.SpectrumProcessing('RBS', [ibl.ibeamai.ExposureScale()]), ibl.ibeamai.SpectrumProcessing('NRA', [ibl.ibeamai.ExposureScale()])], output_transform=[ibl.ibeamai.SpectrumTransform('NRA', ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([0.5])]))])
        metadata = ibl.ibeamai.ModelMetadata(forward, provenance="python-wrapper-test")
        metadata.validate()
        self.assertEqual((metadata.input_width(), metadata.output_width()), (1, 7))
        reference = x.setup.measurements
        requested = ibl.ibeamcore.ExperimentalSetup([
            replace(reference[1], acquisition=ibl.ibeamcore.Acquisition(1000, 10, 8)),
            replace(reference[0], acquisition=ibl.ibeamcore.Acquisition(2000, 10, 8))])
        fixtures = ROOT / "native/ibeamai/tests/fixtures"
        with tempfile.TemporaryDirectory() as tmp:
            package = ibl.ibeamai.Package.from_onnx(fixtures / "forward_multi.onnx", metadata)
            path = Path(tmp) / "forward.ibm"
            package.write(path)
            model = ibl.ibeamai.load_model(path)
            self.assertIsInstance(model, ibl.ibeamai.ForwardModel)
            self.assertEqual(model.metadata.model.reference_setup, x.setup)
            frozen_sample = ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(layer.thickness, [
                replace(species, isotopes=species.isotopes or ibl.ibeamcore.natural_isotopes(species.element))
                for species in layer.species], roughness=layer.roughness,
                porosity_fraction=layer.porosity_fraction, pore_diameter=layer.pore_diameter)
                for layer in x.sample.layers])
            self.assertEqual(model.metadata.model.input_preparation.reference_sample, frozen_sample)
            predicted = model.predict(replace(x, setup=requested))
            np.testing.assert_allclose(predicted["RBS"].counts, [200, 400, 600, 800])
            np.testing.assert_allclose(predicted["NRA"].counts, [125, 150, 175])
            self.assertEqual(len(model.predict_batch([x, x])), 2)
            inverse = ibl.ibeamai.ModelMetadata(ibl.ibeamai.InverseModelMetadata(x.setup, schema, ibl.ibeamai.EdpSchema(['Si', 'O'], 1, True), input_preparation=[ibl.ibeamai.SpectrumProcessing(label, [ibl.ibeamai.ExposureScale()]) for label in ('RBS', 'NRA')]))
            inverse_package = ibl.ibeamai.Package.from_onnx(fixtures / "inverse_multi.onnx", inverse)
            inverse_path = Path(tmp) / "inverse.ibm"
            inverse_package.write(inverse_path)
            inverse_model = ibl.ibeamai.load_model(inverse_path)
            self.assertIsInstance(inverse_model, ibl.ibeamai.InverseModel)
            measured = ibl.ibeamai.InverseInput(requested, {"NRA": [.5, 1, 1.5], "RBS": [2, 4, 6, 8]})
            prediction = inverse_model.predict(measured)
            np.testing.assert_allclose(prediction.values, [[70, 140]])
            np.testing.assert_allclose(prediction.presence_probability, [[.8, .5]])
            self.assertEqual(prediction.posterior_std.shape, (1, 2))
            retained = prediction.values
            self.assertFalse(retained.flags.writeable)
            del prediction
            gc.collect()
            np.testing.assert_allclose(retained, [[70, 140]])
            prepared = inverse_model.predict_reference({"RBS": [1, 2, 3, 4], "NRA": [1, 2, 3]})
            np.testing.assert_allclose(prepared.values, retained)
            with self.assertRaises(ibl.ibeamcore.InferenceError):
                inverse_model.predict(ibl.ibeamai.InverseInput(requested, {"wrong": [1, 2, 3]}))

    def test_optional_training_and_export(self):
        import torch
        from ibeamlab.ibeamai.training import fit
        torch.manual_seed(42)
        model = torch.nn.Linear(1, 4)
        inputs = np.arange(1, 11, dtype=np.float32).reshape(-1, 1) / 10
        targets = inputs * np.arange(1, 5, dtype=np.float32)
        model.eval()
        history = fit(model, inputs, targets, epochs=50, batch_size=5, learning_rate=.05,
                      validation_data=(inputs, targets))
        self.assertFalse(model.training)
        self.assertLess(history.loss[-1], history.loss[0])
        self.assertEqual(len(history.validation_loss), 50)
        x = experiment()
        x = replace(x, setup=ibl.ibeamcore.ExperimentalSetup([x.setup.measurements[0]]))
        metadata = ibl.ibeamai.ModelMetadata(ibl.ibeamai.ForwardModelMetadata(x.setup, ibl.ibeamai.ParameterInputSchema(x.sample, [ibl.ibeamcore.ParameterSpec('thickness', ibl.ibeamcore.LayerThickness(0))]), ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec('RBS', 4)]), input_transform=ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([0.01])])))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trained.ibm"
            package = ibl.ibeamai.export_package(model, torch.from_numpy(inputs[:2]), metadata, path)
            self.assertIsInstance(package, ibl.ibeamai.Package)
            def cpu_exporter(network, example, path, options):
                torch.onnx.export(network, example, path, **options)
            both = ibl.ibeamai.export_package(model, torch.from_numpy(inputs[:2]), metadata,
                Path(tmp) / "both.ibm", cpu_graph_exporter=cpu_exporter)
            self.assertTrue(both.has_cpu_tiled_graph)
            self.assertEqual(ibl.ibeamai.ForwardModel(both).options.graph_variant, "cpu_tiled")
            expected = model(torch.ones(1, 1)).detach().numpy()[0]
            np.testing.assert_allclose(ibl.ibeamai.ForwardModel(package).predict(x)["RBS"].counts, expected, rtol=1e-4)
            with self.assertRaises(FileExistsError):
                ibl.ibeamai.export_package(model, torch.from_numpy(inputs[:2]), metadata, path)


if __name__ == "__main__":
    unittest.main()
