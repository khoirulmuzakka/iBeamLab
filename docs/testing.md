# Implemented tests and CI

Public Python metadata types are checked in the wheel CI jobs, including expected
type errors for incompatible parameter targets and processing operations:

```console
python -m mypy ibeamlab/ibeamai/inference.py ibeamlab/ibeamai/metadata.py ibeamlab/ibeamcore/parameters.py bindings/python/tests/typecheck_metadata.py --follow-imports=silent --ignore-missing-imports --warn-unused-ignores --check-untyped-defs
```

This inventory covers the unified root project. CTest counts test programs
or suites, not individual assertions. Some suites contain several scenarios.

ONNX builds include `python-inference-providers`: CPU option handling, provider
snapshots and explicit CUDA-unavailable errors. On a CUDA build with compatible
hardware/dependencies, set `IBEAMLAB_TEST_CUDA=1` before running CTest to require
GPU forward/inverse, variable layers and batch parity, graph-optimization modes
and invalid-device checks. The C++ package suite then exercises CUDA directly too.
Ordinary hosted CI verifies CPU and unavailable-CUDA behavior without requiring a GPU.

| CTest name | Labels | Implemented coverage |
| --- | --- | --- |
| `ibeamsim` | unit, integration | Analytic RBS and ERDA, foil transport, batch correctness, and native fitting |
| `fitting` | unit, integration | Compiled bounds, valid-row compaction, matched best prediction, composition constraints, cancellation and ARRDE synthetic recovery |
| `python-fitting` | unit, integration, python | Sparse/CSV readers, custom readers, masked and weighted chi-square, detector labels/ROIs, AD/composition/tied parameters, true batch calls, reduced populations, cancellation, parallel fits and optional ONNX parity |
| `core` | unit | Valid/invalid experiments, independent measurement energies, parameter reads/writes, coupled composition updates, rollback, duplicate/unknown targets, nonfinite values, bounds, validation paths, units |
| `processing` | unit | Calibration edges, rebin identity/conservation/partial coverage, invalid grids and aliasing, FFT pileup versus direct convolution, inverse round trip, zero counts and invalid acquisition settings |
| `generation` | integration | Dummy simulation ? shards ? streaming reads; row order, provenance, rewind, overwrite rejection, record/discard/stop policies, cancellation, incomplete/corrupt data rejection and seeded sampling |
| `packages` | integration | Metadata and binary package round trip, overwrite/corruption/normalization rejection; with ONNX enabled: forward/inverse numerical predictions, batch parity, prepared-input parity, ordered scaler/custom pipelines, per-measurement exposure/rebin/pileup corrections, unequal-length multi-spectrum packing and tensor schema rejection |
| `installed-consumer` | integration, deployment | Install the library, configure/build an independent C++ consumer with `find_package`, then run it |
| `python-api` | integration, python | Python domain API, dummy simulation, caller-owned NumPy buffers, dtype rejection, generation callbacks, dataset reads; with ONNX: multi-measurement deployment and PyTorch export parity at two batch sizes |
| `python-wrapper` | integration, python | Root Python package, independent measurement settings, cached experiment conversion, NumPy result lifetime/read-only views, buffer reuse, streaming datasets, failure/cancellation policies; with ONNX: multi-detector metadata/inference, optional training and export |
| `python-surrogate` | integration, python (ONNX builds) | Recurrent surrogate training, staged rates, exact in-epoch resume, safe forced-interrupt fallback, notebook controls without TOML, single-package variable layers, dynamic ONNX Loop at opsets 17/18, physical/direct AD parity, per-detector processing and shape validation |
| `python-data-generation` | integration, python | Multilayer configuration validation without an extension, exact method budgets, compounds/shared 2â€“8 element sets/independent layerwise 1â€“13 element sets, reproducibility, pure samples, parameter columns, dummy generation and selected-element audit artifacts |
| `allocation-benchmark` | performance | 100 rebin+pileup iterations at 5,000 channels; with ONNX, 100 single-detector predictions into reused output at 5,000 channels, checking no counted C++ allocations after warmup |
| `simnra-reference` | integration, licensed, simnra | Five repository XNRA projects; independent fresh COM calculations, two workers, session reuse, forced append-before-delete rebuilds, a 10% layer-thickness change and pileup flags |

`core` can be disabled with `IBEAMLAB_CORE_BUILD_TESTS=OFF`. Python, allocation,
and licensed suites are registered when their corresponding build options are
enabled. Every build includes ONNX Runtime inference and Minion fitting.

## Run locally

```console
cmake -S . -B build/cpu/Release -DIBEAMLAB_BUILD_TESTS=ON
cmake --build build/cpu/Release --config Release --parallel
ctest --test-dir build/cpu/Release -C Release -L unit --no-tests=error --output-on-failure
ctest --test-dir build/cpu/Release -C Release -L integration -LE licensed --no-tests=error --output-on-failure
```

Enable `IBEAMLAB_BUILD_PYTHON=ON` for Python integration and install NumPy/pybind11
in the selected Python environment. ONNX-enabled integration also needs the C++
SDK, PyTorch and ONNX. Build the allocation benchmark with
`IBEAMLAB_BUILD_BENCHMARKS=ON` and run it directly, or also set
`IBEAMLAB_TEST_BENCHMARKS=ON` to register it under the CTest performance label.
Enable `IBEAMLAB_BUILD_SIMNRA_TESTS=ON` for licensed tests in a SIMNRA-enabled
Python build. The allocation benchmark does not enforce a machine-dependent timing threshold.
The inference allocation check intercepts C++ `new` in the executable and, for
static builds, the linked library. It does not measure total heap use or all
ONNX Runtime allocations, and cannot intercept allocations in a Windows DLL. Use the static build
for the library allocation regression; shared builds also check numerical output.
Forward contract tests cover every parameter target type, immutable fields,
invalid physical values, caller-owned output reuse, and changing measurement order.

## GitHub Actions

[`.github/workflows/cpp-tests.yml`](../.github/workflows/cpp-tests.yml) runs on pushes/pull requests changing the
Root/C++ build files, documentation, Python package/tests, examples, packaging,
XNRA references, or CI configuration.
It can also be run manually.

- Windows and Ubuntu, static and shared: unit tests, integration tests including
  Python and installed consumers, and allocation checks. ONNX is required; SIMNRA is disabled.
- Windows and Ubuntu: build a Python wheel from the repository root, install it,
  and run `python -I bindings/python/tests/installed_package.py` to prevent source imports from
  masking installation or shared-library loading problems.
- Ubuntu Debug: ASan and UBSan on unit/integration tests, including installed consumption.
- Windows, static and shared, ONNX Runtime 1.22.1: unit and integration checks,
  including the real inference graphs, PyTorch export parity and allocation checks.
  The Windows SIMNRA adapter is also compile-checked; execution tests labelled
  `licensed` are excluded because GitHub runners do not have SIMNRA installed.

Each job uploads JUnit XML and CTest logs even when tests fail. CI uses the dummy
simulator for simulation/generation integration. Real SIMNRA reference, worker
and cross-section preservation tests remain local-only on a machine with the
licensed COM application. The workflow syntax is checked with actionlint;
hosted Linux/Windows jobs still need execution in GitHub Actions.

## Saved XNRA spectra

The stored curves may be outdated because a project can be saved without
recalculating. They are recorded as diagnostics by default; the licensed test's
pass/fail result uses fresh independent calculations and behavioral checks.
This does not alter reference files or relax numerical output tolerances.

For a strict audit of stored curves, enable
`IBEAMLAB_CHECK_SAVED_SIMNRA_SPECTRA=ON` when configuring a local build. This can fail for the
known outdated RBS no-pileup curve until the project is recalculated and saved.
The script itself also accepts `--check-saved-spectra`.

The independent `tools/simnra/simnra_precision_probe.py` diagnostic reproduces the
composition serialization sensitivity discussed in [SIMNRA notes](simnra.md).
Run standalone SIMNRA diagnostics separately from the integration suite.

## Live generation throughput

The inference provider suite checks population batching, reusable output arrays,
mixed layer counts, independent detector processing, and concurrent loading of
the same package into independent workers. A batch-dependent graph detects
regressions to repeated single-sample execution. With `IBEAMLAB_TEST_CUDA=1`, the
suite also runs mixed CPU/CUDA workers and compares physical population results.
The allocation benchmark checks caller-owned population output and experiment
batch results after warmup, in addition to the single-prediction paths.

Benchmark a layer-input package with the public physical population API:

```console
python native/ibeamai/benchmarks/surrogate_inference.py forward.ibm --extension-dir build/cpu/Release/bin --provider cuda --population 128 --layers 8 --report build/population-throughput.json
```

Use `--provider cpu` for CPU. This compares one population call with repeated
single predictions after warmup, includes host processing/transfers, checks
relative L1 agreement, and reuses output storage. It does not time model loading.

The manual benchmark exercises the actual sampled generation path, including
dataset writing, with separate cold warmup and timed intervals:

```console
python tools/simnra/simnra_generation.py --extension-dir build/cpu/Release/bin --workers 64 --samples 256 --layers 1 --report build/cpu/Release/simnra-throughput.json
```

It uses temporary datasets and compares a serial standard-mode run with bounded
parallel fast-mode generation. Run it separately from other COM diagnostics.
Use `--layers 8` to measure the thicker multilayer system. Fast mode is a distinct
numerical algorithm; the live reference suite compares it against independent
Fast calculations as well as retaining the standard-mode comparisons.

The ONNX allocation benchmark also checks the fitting objective with 5,000-channel
spectra, decreasing populations from 64 to 4 and improving best solutions. It
counts C++ `new` allocations after warmup; this does not measure ONNX Runtime's
internal allocator, Python conversions, optimizer bookkeeping or explicit result
snapshot copies.

## Allocation audit of profile fitting and routing

On Windows, an executable's global `operator new` override does not reliably
intercept allocations inside a shared DLL. The shared benchmark reports that
scope explicitly. Use a static Release build to audit the library itself:

```console
cmake -S . -B build/allocation-audit -DBUILD_SHARED_LIBS=OFF -DIBEAMLAB_BUILD_BENCHMARKS=ON -DIBEAMLAB_BUILD_TESTS=OFF
cmake --build build/allocation-audit --config Release --target ibeamlab_benchmark --parallel
```

Run `build/allocation-audit/bin/ibeamlab_benchmark.exe` on Windows. The new case
covers 32 sublayers, 5,000 channels per detector, one- and two-detector routes,
long labels, and populations cycling through 64, 48, 32, 16, 8 and 4. It warms
maximum capacity, exercises best-result updates, counts C++ `new` allocations,
and fails if that framework path allocates during the measured iterations.

The provider is deliberately allocation-free so the test measures profile
mapping, route handling, prediction copying and objective scoring independently
of a particular neural network or external simulator. Each route retains its own
peak-capacity buffers; this prevents detector-layout changes between routes from
destroying reusable storage. Costs are precomputed where denominators are fixed.

This is not a claim that an entire fit performs no allocations: setup, capacity
growth, explicit result snapshots, optimizer-owned return vectors/history, Python
conversions, SIMNRA result adapters, Minion internals and runtime-internal allocations have separate
ownership and behavior. Changes in sample/species topology may also allocate.
The benchmark's allocation scope is C++ `new`, not all external `malloc` or GPU
allocations. Its timings isolate framework overhead, not end-to-end model speed.
