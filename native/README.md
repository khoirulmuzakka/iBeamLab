# Native modules

| Module | Responsibility |
|---|---|
| [ibeamcore](ibeamcore/) | Experiment and sample types, isotope data, spectra, shared forward-model contracts, rebinning, and pileup. |
| [ibeamsim](ibeamsim/) | Elastic scattering, stopping, transport, detector response, and native simulation batches. |
| [ibeamai](ibeamai/) | Surrogate dataset generation, model packages, ONNX inference, and model-specific pre- and postprocessing. |
| [ibeamfit](ibeamfit/) | Fit objectives, profiles, parameterization, constraints, optimizers, and analysis workflows. |

Each of the three workflow modules uses `ibeamcore`. The fit target consumes
the shared batch predictor and does not link the simulation or inference
targets. The [forward surrogate adapter](ibeamfit/src/adapters/forward_predictor.cpp) in the
compatibility library connects a trained forward model to that predictor.

The [SIMNRA adapter](external/simnra/) lives under `external/` with its COM
implementation and C++ benchmark. It implements the simulator
interface from `ibeamcore`.

The root build assembles the modules as `ibeamlab::ibeamlab`. Public headers
are included by module, for example `<ibeamcore/experiment.h>`,
`<ibeamsim/engine.h>`, `<ibeamai/inference/models.h>`, and
`<ibeamfit/objective.h>`. See the [standalone engine instructions](ibeamsim/README.md)
to build the simulator independently.

The C++ namespaces follow module ownership. Use `ibeamcore::Experiment`,
`ibeamsim::IBeamEngine`, `ibeamai::inference::ForwardModel`, and
`ibeamfit::Objective`. Rebuild compiled C++ clients after updating their
includes and namespace references.
