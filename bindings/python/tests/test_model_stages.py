"""Focused metadata/inference boundary checks; no training or production data."""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if len(sys.argv) > 1:
    sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
import ibeamlab as ibl
from ibeamlab._engine import engine

FIXTURES = ROOT / "native/ibeamai/tests/fixtures"


def experiment():
    return ibl.ibeamcore.Experiment(ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, {"Si": .5, "O": .5})]),
        ibl.ibeamcore.ExperimentalSetup([ibl.ibeamcore.Measurement("RBS", ibl.ibeamcore.Beam("H", 2000),
            acquisition=ibl.ibeamcore.Acquisition(1000, 10, 8))]))


def forward(specs=None):
    x = experiment()
    return ibl.ibeamai.ForwardModelMetadata(x.setup,
        ibl.ibeamai.ParameterInputSchema(x.sample, [ibl.ibeamcore.ParameterSpec("thickness", ibl.ibeamcore.LayerThickness(0))]),
        ibl.ibeamai.SpectraSchema(specs or [ibl.ibeamai.SpectrumSpec("RBS", 4)]))


class StagesTests(unittest.TestCase):
    def test_reference_and_measurement_modes(self):
        f = forward()
        f.output_transform = [ibl.ibeamai.SpectrumTransform("RBS", ibl.ibeamai.TransformPipeline(
            [ibl.ibeamai.MultiplyScale([.1])], direction=ibl.ibeamai.TransformDirection.INVERSE))]
        f.output_preparation = [ibl.ibeamai.SpectrumProcessing("RBS", [ibl.ibeamai.ExposureScale(), ibl.ibeamai.Pileup(4e-7)])]
        package = ibl.ibeamai.Package.from_onnx(FIXTURES / "forward.onnx", ibl.ibeamai.ModelMetadata(f))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forward.ibm"
            package.write(path)
            self.assertEqual(path.read_bytes()[:8], b"IBMODEL1")
            model = ibl.ibeamai.load_model(path)
            self.assertEqual(model.metadata.model.output_transform[0].transform.direction,
                             ibl.ibeamai.TransformDirection.INVERSE)
            x = experiment()
            requested = replace(x, setup=replace(x.setup, measurements=[replace(x.setup.measurements[0],
                acquisition=ibl.ibeamcore.Acquisition(2000, 20, 10))]))
            reference = model.predict_reference(requested)["RBS"].counts
            np.testing.assert_allclose(reference, [1000, 2000, 3000, 4000])
            expected = ibl.ibeamcore.apply_pileup(reference * 2, real_time=20, live_time=10, tau=4e-7)
            np.testing.assert_allclose(model.predict(requested)["RBS"].counts, expected)
            for result in model.predict_reference_batch([requested, x]):
                np.testing.assert_allclose(result["RBS"].counts, reference)

    def test_graph_and_runtime_placements_execute_once(self):
        import onnx
        from onnx import helper as h, numpy_helper as n, TensorProto as t
        with tempfile.TemporaryDirectory() as tmp:
            for input_graph in (False, True):
                for output_graph in (False, True):
                    nodes = []
                    source = "inputs"
                    if input_graph:
                        nodes.append(h.make_node("Mul", [source, "two"], ["scaled_input"]))
                        source = "scaled_input"
                    nodes.append(h.make_node("MatMul", [source, "weights"], ["raw"]))
                    nodes.append(h.make_node("Mul" if output_graph else "Identity",
                        ["raw", "ten"] if output_graph else ["raw"], ["outputs"]))
                    initializers = [n.from_array(np.array([[1, 2, 3, 4]], np.float32), "weights")]
                    if input_graph:
                        initializers.append(n.from_array(np.array(2, np.float32), "two"))
                    if output_graph:
                        initializers.append(n.from_array(np.array(10, np.float32), "ten"))
                    graph = h.make_graph(nodes, "stages", [h.make_tensor_value_info("inputs", t.FLOAT, [None, 1])],
                        [h.make_tensor_value_info("outputs", t.FLOAT, [None, 4])],
                        initializers)
                    path = Path(tmp) / "stages.onnx"
                    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8), path)
                    f = forward()
                    f.input_transform = ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([2])], location=(
                        ibl.ibeamai.TransformLocation.GRAPH if input_graph else ibl.ibeamai.TransformLocation.RUNTIME))
                    f.output_transform = [ibl.ibeamai.SpectrumTransform("RBS", ibl.ibeamai.TransformPipeline(
                        [ibl.ibeamai.MultiplyScale([.1])], direction=ibl.ibeamai.TransformDirection.INVERSE, location=(
                            ibl.ibeamai.TransformLocation.GRAPH if output_graph else ibl.ibeamai.TransformLocation.RUNTIME)))]
                    model = ibl.ibeamai.ForwardModel(ibl.ibeamai.Package.from_onnx(path, ibl.ibeamai.ModelMetadata(f)))
                    np.testing.assert_allclose(model.predict_reference(experiment())["RBS"].counts,
                                               [2000, 4000, 6000, 8000])

    def test_independent_inverse_transforms_and_uncertainty(self):
        x = experiment()
        setup = replace(x.setup, measurements=[x.setup.measurements[0],
            replace(x.setup.measurements[0], label="NRA")])
        metadata = ibl.ibeamai.ModelMetadata(ibl.ibeamai.InverseModelMetadata(setup,
            ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 4), ibl.ibeamai.SpectrumSpec("NRA", 3)]),
            ibl.ibeamai.EdpSchema(["Si", "O"], 1, True),
            input_preparation=[ibl.ibeamai.SpectrumProcessing(label, [ibl.ibeamai.ExposureScale()]) for label in ("RBS", "NRA")],
            input_transform=[ibl.ibeamai.SpectrumTransform("RBS", ibl.ibeamai.TransformPipeline([ibl.ibeamai.StandardScale([0], [2])])),
                             ibl.ibeamai.SpectrumTransform("NRA", ibl.ibeamai.TransformPipeline([ibl.ibeamai.Log1p()]))],
            output_transform=ibl.ibeamai.TransformPipeline([ibl.ibeamai.StandardScale([1, 2], [2, 3])], direction=ibl.ibeamai.TransformDirection.INVERSE)))
        package = ibl.ibeamai.Package.from_onnx(FIXTURES / "inverse_multi.onnx", metadata)
        model = ibl.ibeamai.InverseModel(package)
        spectra = {"RBS": np.array([1, 2, 3, 4.]), "NRA": np.array([1, 2, 3.])}
        ready = np.concatenate([spectra["RBS"] / 2, np.log1p(spectra["NRA"])]).astype(np.float32)[None]
        raw = engine().run_graph(package.to_core(), ready)[0]
        result = model.predict_reference(spectra)
        np.testing.assert_allclose(result.values[0], raw[:2] * [2, 3] + [1, 2])
        np.testing.assert_allclose(result.presence_probability[0], raw[2:4])
        np.testing.assert_allclose(result.posterior_std[0], raw[4:6] * [2, 3])
        requested = replace(setup, measurements=[replace(m, acquisition=ibl.ibeamcore.Acquisition(2000, 10, 8)) for m in setup.measurements])
        physical = model.predict(ibl.ibeamai.InverseInput(requested, {k: v * 2 for k, v in spectra.items()}))
        np.testing.assert_allclose(physical.values, result.values)
        for row in model.predict_reference_batch([spectra, spectra]):
            np.testing.assert_allclose(row.values, result.values)

    def test_reject_ambiguous_or_noninvertible_contracts(self):
        x = experiment()
        for steps in ([ibl.ibeamai.Log1p()], [ibl.ibeamai.MinMaxScale([0], [1], clip=True)]):
            meta = ibl.ibeamai.ModelMetadata(ibl.ibeamai.InverseModelMetadata(x.setup,
                ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 4)]), ibl.ibeamai.EdpSchema(["Si", "O"], 1, True),
                output_transform=ibl.ibeamai.TransformPipeline(steps)))
            with self.assertRaises(ibl.ibeamcore.ValidationError):
                meta.validate()
        f = forward()
        f.input_transform = ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([0])], direction=ibl.ibeamai.TransformDirection.INVERSE)
        with self.assertRaisesRegex(ibl.ibeamcore.ValidationError, "zero scaling"):
            ibl.ibeamai.ModelMetadata(f).validate()
        f = forward([ibl.ibeamai.SpectrumSpec("RBS", 4, ibl.ibeamai.SpectrumState.PILED_UP)])
        f.output_preparation = [ibl.ibeamai.SpectrumProcessing("RBS", [ibl.ibeamai.Pileup(4e-7)])]
        with self.assertRaisesRegex(ibl.ibeamcore.ValidationError, "bare"):
            ibl.ibeamai.ModelMetadata(f).validate()

    def test_direct_population_reference_output_reuse(self):
        x = experiment()
        f = ibl.ibeamai.ForwardModelMetadata(x.setup, ibl.ibeamai.LayerInputSchema(["Si", "O"]),
            ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 5000)]),
            input_transform=ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([.01, .02])]),
            output_transform=[ibl.ibeamai.SpectrumTransform("RBS", ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([2])]))],
            output_preparation=[ibl.ibeamai.SpectrumProcessing("RBS", [ibl.ibeamai.Pileup(1e-12)])])
        model = ibl.ibeamai.ForwardModel(ibl.ibeamai.Package.from_onnx(FIXTURES / "forward_layers.onnx", ibl.ibeamai.ModelMetadata(f)))
        ad = np.ones((4, 3, 2), np.float32) * 50
        saved = ad.copy()
        out = np.empty((4, 5000))
        actual = model.predict_reference_areal_density_batch(ad, out=out)["RBS"]
        self.assertTrue(np.shares_memory(actual, out))
        expected = model.predict_reference_areal_density(ad[0])["RBS"].counts
        np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape))
        self.assertEqual(model.predict_areal_density_batch(ad)["RBS"].shape, (4, 9999))
        np.testing.assert_array_equal(ad, saved)


if __name__ == "__main__":
    unittest.main()
