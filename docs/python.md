# Python interface

The `ibeamlab/` package uses the current C++ library in `native/`. Its physical
objects follow the same sample, measurement and experimental-setup model.
The wrapper provides simulation, generation, streaming datasets, optional
experimental fitting, PyTorch training, format 1 model export and forward/inverse inference.

## Package structure

The Python subpackages follow the native module boundaries.

| Subpackage | Responsibility |
|---|---|
| `ibeamlab.ibeamcore` | Experiments, samples, isotope data, parameter identifiers, measured data, simulation contracts, and spectrum processing |
| `ibeamlab.ibeamsim` | Physical simulation backends and SIMNRA reference projects |
| `ibeamlab.ibeamai` | Dataset generation, model metadata and packages, export, training helpers, and inference |
| `ibeamlab.ibeamfit` | Fitting, depth profiles, analysis workflows, and fit-result export |

Import workflow classes from their owning subpackage.
The low-level native bindings are available through `ibeamlab.native`.

```python
from ibeamlab.ibeamcore import Experiment, Sample
from ibeamlab.ibeamsim import SimnraSimulator
from ibeamlab.ibeamai import ForwardModel
from ibeamlab.ibeamfit import FitObjective
```

## Build and dependencies

See [building.md](building.md) for installation and optional ONNX/SIMNRA builds.
For a source-tree build, add its bin directory (for example, build/cpu/Release/bin)
to PYTHONPATH. The extension and PyTorch are loaded only when used.
When using `compile.bat --release`, the extension directory is
`build/cpu/Release/bin`.

## Measurements and simulation

```python
import ibeamlab as ibl

experiment = ibl.ibeamcore.Experiment(
    ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, {"Si": 0.5, "O": 0.5})]),
    ibl.ibeamcore.ExperimentalSetup([
        ibl.ibeamcore.Measurement("RBS", ibl.ibeamcore.Beam("H", 2000),
                        acquisition=ibl.ibeamcore.Acquisition(1000, 10, 8)),
        ibl.ibeamcore.Measurement("NRA", ibl.ibeamcore.Beam("H", 3000),
                        acquisition=ibl.ibeamcore.Acquisition(2000, 10, 8)),
    ]),
)
result = ibl.ibeamcore.DummySimulator(channels=5000).simulate(experiment)
counts = result["RBS"].counts  # contiguous float64 NumPy array
```

Energies are keV, time is seconds, and thickness is `1e15 atoms/cm2`. Beams may
differ between measurements. Physical value objects are frozen; use
`dataclasses.replace` to construct variations. Experiments cache their C++
representation on first use. Treat `to_core()` as read-only; use
`ibeamlab.native` for mutable C++ workflows.

For SIMNRA, construct `SimnraMethod("RBS", "reference.xnra", "H")` for each
measurement and pass the list to `SimnraSimulator`. Use it as a context manager
to release COM sessions promptly. Result failures are available through
`result.failure` and `result.failed`.

## Generate and read data

```python
plan = ibl.ibeamai.GenerationPlan(experiment, [
    ibl.ibeamcore.vary.layer_thickness(layer=0, bounds=(50, 150)),
    ibl.ibeamcore.vary.beam_energy("RBS", bounds=(1900, 2100)),
])
rows = plan.sample_uniform(100, seed=42)
summary = plan.generate(rows, ibl.ibeamcore.DummySimulator(), "generated-data")
dataset = ibl.ibeamai.open_dataset("generated-data")
for batch in dataset.iter_batches(32):
    pass  # bounded-memory iteration; each record has parameters and result

inputs = dataset.parameters       # successful rows only, physical float64
targets = dataset.spectra("RBS")  # same successful row order
```

Generation never implicitly normalizes concentrations. Supply coupled
composition rows yourself. Bounds affect sampling; explicit generation rows
are checked for physical validity by the core. Destinations must not already
exist. `FailurePolicy.RECORD` retains failures, `DISCARD` omits them, and `STOP`
leaves an incomplete dataset on failure. Cancellation uses
`simulator.request_stop()`; incomplete datasets cannot be opened as complete.
Progress callbacks receive `(completed, total)`.

Dataset iteration includes both successful and failed stored records; discarded
rows have no record. Each iteration opens an independent streaming cursor.
Matrix helpers allocate on demand and include successful rows only. Variable
spectrum lengths require record iteration rather than stacking.

See [DataGeneration](../examples/DataGeneration/README.md) for a complete
TOML-driven multilayer example with regional and compound sampling.

## Metadata and inference

CPU and CUDA execution are session options, independent of package metadata:

```python
options = ibl.ibeamai.InferenceOptions(execution_provider="cuda", device_id=0,
    intra_op_threads=1, inter_op_threads=1, enable_graph_optimizations=True)
model = ibl.ibeamai.load_model("forward.ibm", options=options)  # Also accepts inverse packages.
print(model.options)
print(ibl.ibeamai.available_execution_providers())
```

Packages may include an equivalent CPU-only graph alongside the default graph.
With `graph_variant="auto"` (the default), a single-thread CPU session selects
that optional graph; CUDA and multithread CPU sessions use the default graph.
`model.options.graph_variant` reports the resolved selection. Use
`graph_variant="default"` to force the original graph, or `"cpu_tiled"` to require
the CPU variant (CPU provider, one intra-op thread, and an available variant).
Older single-graph packages continue to work. Thread counts are never changed
implicitly. See [model-format.md](model-format.md) for export and format details.

The default provider is `cpu`. CUDA requires a CUDA-enabled native build and
working runtime dependencies. An unavailable CUDA provider or invalid GPU ID
raises an error; it does not silently create a CPU-only session. CPU shape/control
operators may participate in CUDA graphs. Native inference does not require
PyTorch or Python ONNX Runtime. `allow_tf32=False` is the default; explicitly
enable it to permit reduced-mantissa tensor-core arithmetic after checking accuracy.
Host input/output buffers and tensor handles are reused where addresses/shapes
remain stable. CUDA transfers use ONNX Runtime's device arena and complete before
physical CPU postprocessing begins. `native.run_graph` also accepts native
`InferenceOptions` as its third argument for raw batched graph execution.

Metadata separates physical measurement preparation from numerical training
transforms. The four stages execute as input_preparation, input_transform,
ONNX, output_transform, output_preparation. Forward input preparation packs
physical sample parameters or elemental AD; inverse output preparation is an
`EdpSchema` with ordered elements and a fixed maximum layer count.

```python
schema = ibl.ibeamai.SpectraSchema([
    ibl.ibeamai.SpectrumSpec("RBS", 2998, state=ibl.ibeamai.SpectrumState.BARE),
    ibl.ibeamai.SpectrumSpec("NRA", 3000, state=ibl.ibeamai.SpectrumState.BARE),
])
forward = ibl.ibeamai.ForwardModelMetadata(
    reference_setup=experiment.setup,
    input_preparation=ibl.ibeamai.LayerInputSchema(["Si", "O"]),
    output_spectra=schema,
    input_transform=ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([1e-4])]),
    output_transform=[
        ibl.ibeamai.SpectrumTransform("RBS", ibl.ibeamai.TransformPipeline(
            [ibl.ibeamai.MultiplyScale([.01])], direction=ibl.ibeamai.TransformDirection.INVERSE)),
        ibl.ibeamai.SpectrumTransform("NRA", ibl.ibeamai.TransformPipeline(
            [ibl.ibeamai.StandardScale([0], [25])], direction=ibl.ibeamai.TransformDirection.INVERSE)),
    ],
    output_preparation=[
        ibl.ibeamai.SpectrumProcessing("RBS", [ibl.ibeamai.Rebin(), ibl.ibeamai.ExposureScale(), ibl.ibeamai.Pileup(4e-7)]),
        ibl.ibeamai.SpectrumProcessing("NRA", [ibl.ibeamai.Rebin(), ibl.ibeamai.ExposureScale()]),
    ],
)
metadata = ibl.ibeamai.ModelMetadata(forward, provenance="training-run-42")
metadata.validate()
# package = ibl.ibeamai.Package.from_onnx("model.onnx", metadata)
# package.write("forward.ibm")
```

Store the actual fitted training coefficients. `direction=INVERSE` undoes
operations in reverse order; clipped scaling is not invertible. `location=GRAPH`
declares a transform already embedded in ONNX; the default RUNTIME executes it
outside ONNX. Exporters must declare the graph boundary accurately. A transform
is never fitted or applied in both places by the runtime.

Forward layer graphs accept `[batch,layers,elements]` and have no layer maximum.
`predict(experiment)` packs physical AD; `predict_areal_density(ad)` accepts
contiguous float32 `[layers,elements]`. Runtime transforms skip padding rows.
Each output spectrum has its own numerical transform and physical corrections.

Inverse models use per-detector `input_transform` pipelines after physical
`input_preparation`. Their `output_transform` restores physical EDP units before
`output_preparation=ibl.ibeamai.EdpSchema(elements, layers, uncertainty)` decodes arrays.
With uncertainty, only affine numerical transforms are supported: std is scaled
by absolute scale and probabilities are unchanged.

Reference-condition inference keeps numerical transforms while bypassing physical
measurement corrections:

```python
reference_spectra = forward_model.predict_reference(experiment)
reference_population = forward_model.predict_reference_areal_density_batch(ad_population)
edp = inverse_model.predict_reference({"RBS": reference_counts})
edps = inverse_model.predict_reference_batch(reference_measurements)
```

Use `predict` for measured/requested conditions, and `predict_reference` for
physical inputs/outputs at the packaged reference response. All batch variants
execute one ONNX call. Raw `native.run_graph` expects graph-boundary values and
skips all runtime stages. Layer export still requires an architecture-specific
dynamic `graph_exporter` callback; symbolic axis names do not make a traced loop
dynamic. Model architectures remain application/example code.

The surrogate notebook exposes training scalers separately from export-time
pileup controls. Its output preparation uses rebinning, exposure scaling and
optional requested-time pileup. The full result may have `2*N-1` channels.
`InferenceOptions(apply_pileup=False)` remains a selective override of declared
forward pileup steps; prefer reference prediction when all physical corrections
must be bypassed together.

For differential evolution, evaluate the entire candidate population in one
ONNX call, without constructing sample objects:

```python
# Physical AD, not pre-scaled: [population,layers,elements], metadata element order.
ad = np.ascontiguousarray(candidate_areal_densities, dtype=np.float32)
# Sum of processed detector widths; 2998 is an example for one RBS detector.
out = np.empty((len(ad), 2998), dtype=np.float64)
spectra = model.predict_areal_density_batch(ad, setup=requested_setup, out=out)
rbs = spectra["RBS"]  # [population,processed_channels], a view into out.
```

For population reduction, allocate input/output arrays for the maximum population
and pass contiguous active slices such as `ad[:n]` and `out[:n]`. Native buffers
retain their capacity when the population shrinks. ONNX tensor wrappers are
recreated when shapes change; this does not copy their backing arrays and does
not guarantee allocation-free execution inside ONNX Runtime.

Reuse `out` for subsequent iterations. Returned
arrays change when that storage is overwritten; omit `out` for independently
owned results. An empty preprocessing pipeline borrows compatible float32 AD;
otherwise the model retains its preprocessing scratch. The graph output and
detector-processing workspaces are also retained. Python dictionary/view objects
are still created per call; ONNX Runtime manages its own internal allocations.
`setup` applies to every candidate in this population. Different fitting workers
can each own their own model with CPU or CUDA options and run concurrently.

`ForwardModel.predict_batch(experiments)` also executes one graph call, padding
layer inputs to the batch's maximum layer count and applying each experiment's
requested detector processing afterward. `InverseModel.predict_batch(inputs)`
prepares inputs independently, then executes one graph call. Empty batches return
empty results without running ONNX. A graph with a fixed batch axis must receive
that exact batch size; unsupported sizes raise an error rather than running a
hidden loop over individual predictions. Model loading releases the Python GIL,
as do graph execution and native population processing.

Inverse metadata defines `reference_setup`, `input_spectra` and a fixed-layer
`EdpSchema` in `output_preparation`. Physical `input_preparation` and numerical
`input_transform` are independently configured per detector. `output_transform`
restores physical elemental areal densities after the graph.

Inverse input uses `InverseInput(setup, {"RBS": counts, "NRA": other_counts})`.
Spectra are matched by label independently of caller order. Predictions expose
`values`, `presence_probability` and `posterior_std` as `[layer, element]` arrays.
`predict_reference` skips physical preparation while retaining tensor and EDP
processing. Model instances must not be called concurrently; use one per worker.
`Package.metadata` is a snapshot; assign an edited snapshot back to update it.

## Optional training and export

`ibeamlab.ibeamai.training.fit` trains a user-supplied CPU PyTorch model with optional
validation data, optimizer and loss. Inputs and targets must already be in
training units. It returns epoch losses and restores the model's original
training/evaluation mode. Architecture selection remains with the caller.

```python
from ibeamlab.ibeamai.training import fit
# history = fit(torch_model, scaled_inputs, scaled_targets,
#               validation_data=(validation_inputs, validation_targets))
# ibl.ibeamai.export_package(torch_model, example_tensor, metadata, "model.ibm")
```

`example_tensor` is preprocessed float32 CPU data shaped `[batch, input_width]`.
Export checks raw PyTorch/ONNX parity at two batch sizes by default, then stores
the graph and processing metadata in format 1. Declare operations outside the
graph only once. Export verification requires ONNX-enabled C++ inference.

## Array ownership and lower-level access

Spectrum arrays use double precision. Existing compatible float64 arrays are
accepted without a Python-side copy; crossing vector-based bindings still
materializes C++ storage. Result arrays are read-only NumPy views that retain
their C++ owner, avoiding intermediate lists and additional count-array copies.
Use `.copy()` if a writable result is required. For
rebinning and pileup, pass reusable `output=` arrays and a `PileupWorkspace` to
avoid repeated Python buffer allocation.

`from ibeamlab import native` exposes the current C++ bindings, including raw
metadata, readers/writers and model execution. It does not use the archived
extension from `old/`. See [test_wrapper.py](../bindings/python/tests/test_wrapper.py) for executable examples and
[testing.md](testing.md) for test commands.

### Isotope compositions

```python
natural_si = ibl.ibeamcore.Species("Si", 1.0)  # Empty list uses iBeamLab's natural mixture.
enriched_si = ibl.ibeamcore.Species("Si", 1.0, (ibl.ibeamcore.Isotope(28, 0.9), ibl.ibeamcore.Isotope(29, 0.1)))
natural_fractions = ibl.ibeamcore.natural_isotopes("Si")
atomic_masses = ibl.ibeamcore.isotope_data("Si")

schema = ibl.ibeamai.LayerInputSchema(["Si", "O"], isotope_compositions=[
    ibl.ibeamai.ElementComposition("Si", enriched_si.isotopes),
])
```

Element concentration and isotope fraction have separate normalization: element
concentrations sum to one per layer, isotope fractions sum to one per element.
The schema above declares enriched silicon and natural oxygen at any layer count.
Inference accepts only compositions matching those assumptions. Package export
freezes all fractions explicitly. Re-export packages produced with earlier metadata.

## Detector geometry

Each `Detector` owns a `Geometry`; different measurements may use different angles.
All values are degrees, with the conventions described in the
[SIMNRA User's Guide](https://mam.home.ipp.mpg.de/SIMNRA-Users-Guide.pdf).

```python
detector = ibl.ibeamcore.Detector(resolution=15, geometry=ibl.ibeamcore.Geometry(
    incidence_angle=0, exit_angle=15, scattering_angle=165))
method = ibl.ibeamsim.SimnraMethod("RBS", "reference.xnra", "H")
reference_geometry = method.reference_geometry()  # Reads the actual XNRA values.
```

The incidence angle is measured from the inward surface normal; the exit angle
from the outward normal; scattering is between incident and outgoing paths.
Incidence is in `[0,90)`, exit/scattering in `[0,180]`. Exit values above 90 support
transmission. Validation checks whether the three directions can coexist, including
non-coplanar arrangements. It does not impose `alpha + beta + theta = 180`.
Default geometry is `(0,0,180)`; supply actual angles for physical simulations.
XNRA reference helpers reject ambiguous multiple-spectrum references. The
DataGeneration example imports reference angles when its configuration omits them.

Use `vary.incidence_angle`, `vary.exit_angle`, and `vary.scattering_angle` for
physical parameter columns. Coupled angle rows must remain physically consistent.
A forward parameter model can declare angle inputs; variable-layer elemental AD
and inverse models currently require their package reference geometry. Rebinning,
exposure and pileup operations do not allow changes to fixed model angles.

## Python-defined simulation backends

```python
class MySimulator(ibl.ibeamcore.Simulator):
    def simulate(self, experiment):
        # Call your Python simulator using experiment.sample and experiment.setup.
        return {m.label: calculate_spectrum(experiment, m)
                for m in experiment.setup.measurements}

backend = MySimulator()
summary = plan.generate(rows, backend, "datasets/custom", batch_size=256)
```

No base constructor, binding classes or explicit conversions are needed. Each
result can be a mapping from measurement labels to count arrays, or a
`SimulationResult`. Successful results must include exactly the requested labels.
Override the `provenance` property to record simulator version and physics settings.

The default `simulate_batch` calls `simulate` for each input and turns ordinary
per-input exceptions into `SimulationFailure` results. Generation applies its
STOP/RECORD/DISCARD policy to these results. A batch override must return one result
per input in order; use failed `SimulationResult` entries for per-row failures.
An exception raised by a batch override aborts the batch. KeyboardInterrupt is
propagated. A batch override can poll `self.stopped` and use `self.request_stop()`;
call `reset_stop()` before reusing a cancelled backend. Generation reports Python
backend progress after a callback completes, before buffered records are committed.

The adapter is cached, holds its Python owner weakly, and acquires the GIL only for
Python callbacks. Built-in native backends retain their existing execution path.
Calls on an instance must be serialized. See
[the Python backend example](../examples/Simulation/python_backend.py).

## Experimental fitting

`MeasuredSpectrum` owns counts, optional channel validity and known variances.
`MeasuredData` pairs observations with an explicit setup, without assuming a
sample. `read_spectrum` reads counts, channel/count files or CSV; custom readers
can be registered in Python. `FitProblem` adds an initial sample, bounded
parameters and a forward model or simulator. `fit` runs native batched ARRDE;
`FitObjective.evaluate_batch` also supports external optimizers and caller-owned
cost buffers. See [the fitting guide](fitting.md) for constraints, detector
selection, chi-square definitions, cancellation and concurrency.
