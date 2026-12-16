"""Small synthetic profile fit; no SIMNRA or model package required."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-dir", type=Path)
    args = parser.parse_args()
    if args.extension_dir:
        sys.path.insert(0, str(args.extension_dir.resolve()))
    import ibeamlab as ibl
    profile = ibl.ibeamfit.ProfileModel((ibl.ibeamfit.ProfileLayer(
        ibl.ibeamcore.Layer(1000, {"Si": .5, "O": .5}),
        (ibl.ibeamfit.polynomial(1, -1), ibl.ibeamfit.polynomial(0, 1)), sublayers=12),))
    setup = ibl.ibeamcore.ExperimentalSetup([ibl.ibeamcore.Measurement("RBS", ibl.ibeamcore.Beam("H", 2000))])
    simulator = ibl.ibeamcore.DummySimulator(channels=64)
    observed = simulator.simulate(ibl.ibeamcore.Experiment(profile.discretize(), setup))
    data = ibl.ibeamcore.MeasuredData(setup, [ibl.ibeamcore.MeasuredSpectrum("RBS", observed["RBS"].counts)])
    problem = ibl.ibeamfit.FitProblem(data, profile.reference_sample(), [], simulator, profile=profile,
                profile_parameters=[ibl.ibeamfit.ProfileParameter(0, 0, 1, (-1, 0), "silicon_slope")])
    result = ibl.ibeamfit.fit(problem, max_evaluations=100, population_size=8)
    print("Synthetic workflow check; DummySimulator is not a physical simulator.")
    print("Cost:", result.cost, "Parameters:", result.parameters)


if __name__ == "__main__":
    main()
