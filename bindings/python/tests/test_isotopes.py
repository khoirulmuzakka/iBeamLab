"""Scientific isotope defaults, package assumptions and inference compatibility."""
from dataclasses import replace
from pathlib import Path
import os
import sys
import tempfile
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
import ibeamlab as ibl


def experiment(isotopes=()):
    return ibl.ibeamcore.Experiment(ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, [ibl.ibeamcore.Species("Si", .5, isotopes),
                                                      ibl.ibeamcore.Species("O", .5)])]),
        ibl.ibeamcore.ExperimentalSetup([ibl.ibeamcore.Measurement("RBS", ibl.ibeamcore.Beam("H", 2000))]))


def package(compositions=(), sequence=True):
    x = experiment()
    schema = (ibl.ibeamai.LayerInputSchema(["Si", "O"], compositions) if sequence else
              ibl.ibeamai.ParameterInputSchema(x.sample, [ibl.ibeamcore.ParameterSpec("thickness", ibl.ibeamcore.LayerThickness(0))]))
    metadata = ibl.ibeamai.ModelMetadata(ibl.ibeamai.ForwardModelMetadata(x.setup, schema,
        ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec("RBS", 5000 if sequence else 4)])))
    return ibl.ibeamai.Package.from_onnx(ROOT / "native/ibeamai/tests/fixtures" /
                               ("forward_layers.onnx" if sequence else "forward.onnx"), metadata)


class IsotopeTests(unittest.TestCase):
    def test_natural_and_explicit_sample_validation(self):
        natural = ibl.ibeamcore.natural_isotopes("Si")
        self.assertEqual({i.mass_number for i in natural}, {28, 29, 30})
        self.assertAlmostEqual(sum(i.fraction for i in natural), 1)
        self.assertTrue({28, 29, 30}.issubset({i.massNumber for i in ibl.ibeamcore.isotope_data("Si")}))
        experiment().to_core().validate()
        experiment(natural).to_core().validate()
        experiment((ibl.ibeamcore.Isotope(28),)).to_core().validate()
        for values in ((ibl.ibeamcore.Isotope(999),), (ibl.ibeamcore.Isotope(28, .5), ibl.ibeamcore.Isotope(28, .5))):
            with self.assertRaises(ValueError): experiment(values).to_core()
        with self.assertRaises(ibl.ibeamcore.ValidationError): ibl.ibeamcore.Isotope(0)
        self.assertEqual(ibl.ibeamcore.natural_isotopes("Tc"), ())
        with self.assertRaises(ValueError): ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(1, {"Tc": 1})]).to_core()

    def test_natural_inference_and_enrichment_rejection(self):
        for sequence in (True, False):
            model = ibl.ibeamai.ForwardModel(package(sequence=sequence))
            expected = model.predict(experiment())["RBS"].counts
            values = ibl.ibeamcore.natural_isotopes("Si")
            for composition in (values, values[::-1], (*values, ibl.ibeamcore.Isotope(31, 0.0))):
                actual = model.predict(experiment(composition))["RBS"].counts
                np.testing.assert_array_equal(actual, expected)
            with self.assertRaises(ibl.ibeamcore.InferenceError):
                model.predict(experiment((ibl.ibeamcore.Isotope(28),)))

    def test_enriched_model_and_package_round_trip(self):
        p = package([ibl.ibeamai.ElementComposition("Si", (ibl.ibeamcore.Isotope(28),))])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.ibm"
            p.write(path)
            reopened = ibl.ibeamai.Package.open(path)
        schema = reopened.metadata.model.input_preparation
        self.assertEqual([c.element for c in schema.isotope_compositions], ["Si", "O"])
        self.assertEqual(schema.isotope_compositions[0].isotopes, (ibl.ibeamcore.Isotope(28),))
        self.assertTrue(schema.isotope_compositions[1].isotopes)
        model = ibl.ibeamai.ForwardModel(reopened)
        model.predict(experiment((ibl.ibeamcore.Isotope(28),)))
        with self.assertRaisesRegex(ibl.ibeamcore.InferenceError, "Si"):
            model.predict(experiment())
        with self.assertRaisesRegex(ibl.ibeamcore.InferenceError, "Si"):
            model.predict(experiment(ibl.ibeamcore.natural_isotopes("Si")))

    def test_invalid_model_assumptions(self):
        for compositions in ([ibl.ibeamai.ElementComposition("C")],
                [ibl.ibeamai.ElementComposition("Si"), ibl.ibeamai.ElementComposition("Si")],
                [ibl.ibeamai.ElementComposition("Si", (ibl.ibeamcore.Isotope(999),))]):
            with self.assertRaises((ValueError, ibl.ibeamcore.ModelPackageError)):
                package(compositions)

    @unittest.skipUnless(os.environ.get("IBEAMLAB_TEST_SIMNRA") == "1", "licensed SIMNRA check")
    def test_simnra_natural_enriched_and_restored(self):
        from bindings.python.tests.simnra.simnra_xnra import load_reference
        from ibeamlab import native
        from ibeamlab.ibeamcore.sample import experiment_from_core
        reference = ROOT / "xnra/Ref_RBS_LiCOFNaAlSiPSTiMnFeCoNiCuH_nopu.xnra"
        raw, _, _ = load_reference(reference, native)
        x = experiment_from_core(raw)
        x = replace(x, setup=ibl.ibeamcore.ExperimentalSetup([replace(x.setup.measurements[0], label="RBS")]))
        explicit = replace(x, sample=ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(layer.thickness, [
            replace(species, isotopes=ibl.ibeamcore.natural_isotopes(species.element)[::-1])
            for species in layer.species]) for layer in x.sample.layers]))
        enriched = replace(x, sample=ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(layer.thickness, [
            replace(species, isotopes=(ibl.ibeamcore.Isotope(28),)) if species.element == "Si" else species
            for species in layer.species]) for layer in x.sample.layers]))
        with ibl.ibeamsim.SimnraSimulator([ibl.ibeamsim.SimnraMethod("RBS", reference, x.setup.measurements[0].beam.particle)],
                                workers=1, fast_calculation=True) as simulator:
            def predict(value):
                result = simulator.simulate(value)
                self.assertIsNone(result.failure)
                return result["RBS"].counts
            baseline, specified = predict(x), predict(explicit)
            altered, restored = predict(enriched), predict(x)
        def padded(a, b):
            n = max(len(a), len(b))
            return np.pad(a, (0, n-len(a))), np.pad(b, (0, n-len(b)))
        np.testing.assert_allclose(*padded(specified, baseline), rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(*padded(restored, baseline), rtol=1e-10, atol=1e-8)
        a, b = padded(altered, baseline)
        self.assertGreater(np.max(np.abs(a-b)), 1e-6)

    def test_export_rejects_conflicting_training_mixtures(self):
        from dataclasses import asdict
        from examples.ibeamnet.data import model_isotope_compositions
        def source(x): return {"reference": asdict(x)}
        manifest = {"elements": ["Si", "O"], "sources": [source(experiment()),
                     source(experiment(ibl.ibeamcore.natural_isotopes("Si")[::-1]))]}
        compositions = model_isotope_compositions(manifest)
        self.assertEqual([c.element for c in compositions], ["Si", "O"])
        manifest["sources"].append(source(experiment((ibl.ibeamcore.Isotope(28),))))
        with self.assertRaisesRegex(ValueError, "Si"):
            model_isotope_compositions(manifest)


if __name__ == "__main__": unittest.main()
