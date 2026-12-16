"""Licensed local SIMNRA diagnostics and project-export integration check."""
from pathlib import Path
from dataclasses import replace
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
if len(sys.argv)>1 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
import ibeamlab as ibl
from ibeamlab import native
from ibeamlab.ibeamcore.sample import experiment_from_core
from bindings.python.tests.simnra.simnra_xnra import load_reference, recalculate_reference


class SimnraDiagnosticsTests(unittest.TestCase):
    def test_elemental_spectra_and_export(self):
        reference = ROOT/"xnra/Ref_RBS_LiCOFNaAlSiPSTiMnFeCoNiCuH_nopu.xnra"
        raw, _, _ = load_reference(reference, native)
        x = experiment_from_core(raw)
        # Binary-exact fractions isolate the layer round trip from decimal normalization.
        nmc_ratios = [(4, 3, 1), (3, 4, 1), (3, 2, 3), (2, 3, 3), (6, 1, 1)]
        layers = tuple(
            ibl.ibeamcore.Layer(20_000, {"Li": .25, "O": .5, "Ni": ni/32, "Mn": mn/32, "Co": co/32})
            for ni, mn, co in nmc_ratios
        )
        x = replace(x, sample=ibl.ibeamcore.Sample(layers),
                    setup=ibl.ibeamcore.ExperimentalSetup([replace(x.setup.measurements[0], label="RBS")]))
        method = ibl.ibeamsim.SimnraMethod("RBS", reference, x.setup.measurements[0].beam.particle)
        with ibl.ibeamsim.SimnraSimulator([method], workers=1, fast_calculation=True, capture_elemental=True) as simulator:
            self.assertTrue(simulator.capabilities.elemental_spectra)
            self.assertTrue(simulator.capabilities.project_export)
            result = simulator.simulate(x)
            self.assertIsNone(result.failure)
            self.assertTrue(result.elemental_spectra["RBS"])
            self.assertTrue(all(np.isfinite(v).all() for v in result.elemental_spectra["RBS"].values()))
            counts = next(iter(result.elemental_spectra["RBS"].values()))
            expected_counts = counts.copy()
            self.assertEqual(counts.dtype, np.float64)
            self.assertFalse(counts.flags.writeable)
            self.assertFalse(counts.flags.owndata)
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory)/"fitted.xnra"
                simulator.export_project(x, target, measured=result["RBS"].counts)
                self.assertTrue(target.is_file())
                saved = ET.parse(target).findall("./{*}sample/{*}structure/{*}layeredstructure/{*}layers/{*}layer")
                self.assertEqual(len(saved), len(layers))
                for actual, expected in zip(saved, layers):
                    self.assertAlmostEqual(float(actual.findtext("{*}layerthickness")), expected.thickness)
                    composition = {}
                    for item in actual.findall("{*}layerelements/{*}layerelement"):
                        # The reference can export natural Ni as separate isotope entries.
                        element = item.findtext("{*}name").strip().lstrip("0123456789")
                        fraction = float(item.findtext("{*}concentration"))
                        composition[element] = composition.get(element, 0.) + fraction
                    self.assertEqual(composition.keys(), expected.composition.keys())
                    np.testing.assert_allclose([composition[e] for e in expected.composition],
                                               list(expected.composition.values()), rtol=0, atol=1e-12)
                reloaded, _, _, _, _ = recalculate_reference(target, fast=True, capture_elemental=True)
                expected_total = result["RBS"].counts
                with self.assertRaises(RuntimeError):
                    simulator.export_project(x, target)
        del result
        np.testing.assert_array_equal(counts, expected_counts)
        np.testing.assert_allclose(reloaded, expected_total, rtol=1e-9, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
