# Sequential iBeamNet-Surr postprocessing benchmark

## Mixed eight-GPU/four-CPU free-running mode

`IBEAMLAB_BENCHMARK_HYBRID=1` measures GPU-only (eight active sessions), CPU-only
(four active sessions) and mixed (all twelve active sessions) configurations.
All twelve models remain resident throughout the comparison. Each has its own
buffers, FFT workspace, output storage and one persistent host worker. CPU ONNX
sessions use one intra-operation thread and one inter-operation thread. GPU
sessions share the RTX A4000, have one host inference thread each, and disable
TF32. All use the same eight-layer samples and default 5,995-channel processed
output. Host workers are pinned to group-0 logical processors 8,10,...,30.

Workers run independently until a shared two-second deadline. Every batch started
before the deadline is completed and counted. Wall time runs from the synchronized
start until the last in-flight batch finishes. GPU and CPU completed-spectrum counts
are recorded separately. This avoids requiring equal batch counts from workers
with different speeds. It measures aggregate free-running service throughput,
including the final drain, rather than latency for a fixed-size mixed population.

There are 15 warmup calls per condition, three rewarm calls per block, and seven
rounds with randomized condition order (seed 4051). The same six per-instance
batch sizes are used in all three configurations. Throughputs from this mode
are not directly interchangeable with the earlier equal-work concurrent mode,
which makes every active worker complete the same number of calls and waits
for the slowest one. This distinction also affects GPU-only results when GPU
sessions receive unequal shares of execution time.

Recorded run: `../runs/inference_20261129_hybrid_8gpu_4cpu/`.

| Batch per instance | 4 CPU only | 8 GPU only | 8 GPU + 4 CPU |
|---:|---:|---:|---:|
| 8 | 2433 | 1130 | 3292 |
| 16 | 2630 | 2402 | 4668 |
| 32 | 2649 | 4326 | 6747 |
| 64 | 2674 | 7608 | 9654 |
| 128 | 2597 | 11831 | 12959 |
| 256 | 2334 | 14817 | 15223 |

Values are median aggregate spectra/s over seven timing blocks. All 126 blocks
completed, all twelve worker affinity checks passed, and maximum per-spectrum
relative L1 disagreement between initial CPU/GPU session predictions was 9.64e-7
(tolerance 1e-4). `comparison_flat.csv` contains the readable comparison;
`hybrid.csv` contains every timed block, including actual GPU and CPU completed
spectrum counts, total wall time and the resulting aggregate rate. Summary data,
source/package/input fingerprints and PDF/PNG plots are saved alongside it.
The whole prediction path includes input preparation, transfers and physical
postprocessing. The approximately 15,200 spectra/s result belongs to batch 256
in this explicit configuration; batch 128 gives approximately 13,000 spectra/s.

## Eight concurrent GPU instances (2026-11-29)

Set `IBEAMLAB_BENCHMARK_CONCURRENT=1` and `IBEAMLAB_BENCHMARK_WORKERS=8`
to compare one, four and eight active GPU sessions in the same randomized run.
All eight sessions remain resident on the single RTX A4000. Persistent workers
are pinned to group-0 logical processors 8, 10, 12, 14, 16, 18, 20 and 22. Each
session has one host inference thread, independent scratch/FFT workspaces and
TF32 disabled. The pipeline and inputs match the four-instance experiment.

Results: `../runs/inference_20261129_eight_gpu_instances/`.

| Batch per instance | One active, spectra/s | Four active, aggregate spectra/s | Eight active, aggregate spectra/s |
|---:|---:|---:|---:|
| 8 | 878 | 1534 | 1119 |
| 16 | 1333 | 3087 | 2345 |
| 32 | 1737 | 4983 | 4236 |
| 64 | 2086 | 6646 | 6899 |
| 128 | 2296 | 7334 | 9222 |
| 256 | 2419 | 7574 | 9912 |

At batch 256 per instance, aggregate batch size is 2,048 and speedup is 4.10
relative to one active session, or 1.31 relative to four active sessions. Eight
instances improve throughput at large batches, but underperform four instances
at batches 8--32. This establishes configuration-dependent scaling rather than
a general benefit from increasing instance count. Independent instances agreed
exactly in the initial prediction comparison. All 126 timing blocks completed
(3 concurrency levels x 6 batches x 7 rounds) and all eight worker affinity
checks passed. CSV records, comparison tables, provenance and plots are archived.

The standard concurrent mode still defaults to four resident sessions when
`IBEAMLAB_BENCHMARK_WORKERS` is unset. The eight-resident run provides its own
single/four-active baselines; differences from earlier runs reflect separate
measurements and the changed resident-session setup.

## Four concurrent GPU instances (2026-11-29)

Set `IBEAMLAB_BENCHMARK_CONCURRENT=1` to measure four independent GPU sessions
sharing the RTX A4000. Four persistent host workers own separate model buffers,
output storage and FFT workspaces. Workers are pinned to logical processors
8, 10, 12 and 14 in processor group 0. Each session has one inference host thread
and TF32 disabled. The same full physical prediction pipeline, eight-layer inputs,
package and 5,995-channel output are used as in the single-instance benchmark.

One-active and four-active cases are measured in the same run, with all four
sessions resident in both cases. Each task processes the specified batch size
**per instance**. A start/finish barrier measures wall time until every active
worker completes its calls; throughput is total spectra across all workers divided
by wall time. Fifteen warmup steps per condition, three rewarm steps per timing
block, seven randomized rounds (seed 3079), and adaptive approximately 0.5-second
blocks reduce startup/order effects. The main thread performs no inference.

Results: `../runs/inference_20261129_four_gpu_instances/`.

| Batch per instance | One active instance, spectra/s | Four active instances, aggregate spectra/s | Speedup |
|---:|---:|---:|---:|
| 8 | 882 | 1545 | 1.75 |
| 16 | 1337 | 3206 | 2.40 |
| 32 | 1753 | 5084 | 2.90 |
| 64 | 2086 | 6846 | 3.28 |
| 128 | 2304 | 7390 | 3.21 |
| 256 | 2418 | 7674 | 3.17 |

Independent-session predictions agreed exactly in the initial full 256-sample
comparison. All 84 timing blocks completed (2 instance counts x 6 batch sizes x
7 rounds), and all worker affinity checks passed. Data and GPU compute are shared;
separate workspaces allow CPU postprocessing of different sessions to overlap.
The result is approximately threefold rather than fourfold scaling at large batches.
`concurrent.csv`, `summary.csv`, `comparison.csv`, metadata, and PDF/PNG plots
retain timings, spread, speedups and provenance. The aggregate batch at batch
256 per instance is 1,024 spectra.

Use the same DLL search-path environment and executable command below with a new
output directory; set `IBEAMLAB_BENCHMARK_CONCURRENT=1` and unset the diagnostic
flag for clarity. No production inference implementation was changed.

## Overall batch inference benchmark

`inference.cpp` times the actual native `ForwardModel::predict_batch` measurement-domain
path, including physical input packing, numerical transforms, ONNX execution,
CPU/GPU transfers, rebinning, exposure scaling, pileup/live-time correction,
validation and output writes. Inputs are 256 real eight-layer samples selected
with seed 59 from the acquisition benchmark. All six batch sizes use prefixes of
the same shuffled inputs, identical settings and the unchanged package. Output
is 5,995 channels, from the packaged 2,998-channel rebin grid.

Recorded results: `../runs/inference_20261127_batches/`. Each provider uses one
model session, with five warmup calls per shape and seven repeated timing blocks.
The blocks adapt their iteration count to approximately 0.3 seconds. Package/session
initialization, sample-object creation, disk I/O and Python wrappers are excluded.
Reusable native output storage is supplied. GPU timings include synchronization
implicitly because the API returns fully processed host spectra after ONNX Run.

The CPU is an AMD Ryzen Threadripper PRO 5995WX, measured with one and eight ONNX
intra-operation threads (one inter-operation thread). The GPU is an NVIDIA RTX
A4000 with TF32 disabled and one host inference thread. Postprocessing is sequential
on the host for both providers. The main benchmark thread is pinned to logical
processor 8 in group 0; CPU inference workers may run on other processors.
Median throughput in spectra/s:

| Batch | CPU, 1 thread | CPU, 8 threads | GPU |
|---:|---:|---:|---:|
| 8 | 698 | 1467 | 886 |
| 16 | 730 | 1591 | 1333 |
| 32 | 730 | 1577 | 1751 |
| 64 | 735 | 1638 | 2090 |
| 128 | 735 | 1566 | 2302 |
| 256 | 726 | 1588 | 2425 |

All providers and batch sizes were compared against CPU single-thread predictions
for identical samples. Maximum per-spectrum relative L1 difference was 1.03e-6
(threshold 1e-4). CSV timing blocks, aggregated latency/throughput, provenance,
agreement checks and PDF/PNG throughput plots are saved in the recorded directory.
The initial GPU peak at batch 64 did not reproduce with longer warmup and randomized
measurement order. The table uses the corrected FP32 GPU results from
`../runs/inference_20261127_gpu_diagnostic/`; CPU figures are from the original run.
The original raw measurements remain archived; use `summary_corrected.csv` for
the updated comparison. The throughput plot has also been refreshed.

Runtime: ONNX Runtime 1.25.20260427.3.8a77e45, CUDA runtime 12.9.79,
cuBLAS 12.9.2.10 and cuDNN 9.26 for CUDA 12.9. Missing CUDA 12 components were
installed only into `build/benchmark-cuda12-runtime/`, leaving global environments
unchanged. The executable requires the matching ONNX DLL beside it to avoid the
older Windows system ONNX DLL; the CMake target copies those binaries after build.

```powershell
cmake --build build/postprocessing-benchmark --config Release --target inference_benchmark
$runtimeDirs = Get-ChildItem "$PWD\build\benchmark-cuda12-runtime" -Recurse -Filter '*.dll' | ForEach-Object { $_.DirectoryName } | Sort-Object -Unique
$env:IBEAMLAB_BENCHMARK_DLL_DIRS = "$PWD\build\cuda\Release\bin;C:\Program Files\NVIDIA\CUDNN\v9.26\bin\12.9\x64;" + ($runtimeDirs -join ';')
build/postprocessing-benchmark/Release/inference_benchmark.exe examples/ibeamnet/packages/forward.ibm examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin NEW_OUTPUT_DIRECTORY
```

Create the output directory first. Input file: three little-endian uint64 dimensions
(256, 8, 13), followed by float64 thicknesses [256,8] and float64 concentrations
[256,8,13], both row-major. `protocol.json` records input/package/library fingerprints
and the chosen sample indices. Three configurations each measure the same six
batch sizes: 8, 16, 32, 64, 128, 256.

## Postprocessing-only measurement

`main.cpp` benchmarks the native kernel sequence used by
`ForwardModel::Impl::finish_spectrum` in `native/ibeamai/src/inference/models.cpp`, without
executing ONNX. It reproduces the float-to-double copy, packaged numerical output
transform, per-call channel-edge construction, rebinning, exposure scaling, pair-sum
pileup/live-time correction, validation and final result copy. It calls the same
public C++ kernels and loads the transform and pileup parameters from `forward.ibm`.
This is a kernel-sequence microbenchmark, not instrumentation of the private
inference function itself and not end-to-end inference throughput.

The benchmark is single-threaded and pins its thread to logical processor 8 in
Windows processor group 0. All spectra are processed sequentially; there are no
concurrent sessions or GPU operations. Buffers and FFT workspaces are warmed and
reused, matching steady-state inference. Package loading, first-call allocations,
file I/O, Python overhead, neural inference and sample-input preparation are excluded.

Two grid sizes are measured: the packaged default (2,998 rebin channels, 5,995
full-support pileup output channels) and the expanded evaluation grid (8,193 and
16,385 channels). Both start from the same 2,998-channel network output. Three
calibration/exposure settings are measured for each grid. There are 128 warmup
calls followed by seven timed blocks of 512 spectra per condition and stage.
Isolated stage timings are diagnostics and need not sum to the full sequence time.

## Recorded run

Results: `../runs/postprocessing_20261127_sequential/`.

- CPU: AMD Ryzen Threadripper PRO 5995WX (one logical processor used).
- Compiler: MSVC 19.44, x64 Release `/O2`.
- Six saved held-out surrogate outputs, cycled across iterations, restored to raw
  numerical network units before timing. The package transform restores physical counts.
- Pileup resolving time: 400 ns; live/real time ratio: 0.8.
- Median default-grid full postprocessing: approximately 350 microseconds/spectrum,
  or 2,850 spectra/s. Expanded-grid postprocessing: approximately 1.46 ms/spectrum,
  or 685 spectra/s.

`protocol.json` records input, package, source and runtime-library fingerprints;
`native_metadata.json` records compiler, affinity and iteration settings;
`timings.csv` contains every timing block and `summary.csv`/`summary.json` contain
aggregates. `verification.json` confirms that the C++ benchmark output exactly
matches independently composed public Python processing calls for setting 4.

## Rebuild and rerun the recorded inputs

Run from the repository root, with the CUDA-build native library available:

```powershell
cmake -S examples/ibeamnet/evaluate/benchmark_postprocessing -B build/postprocessing-benchmark -G "Visual Studio 17 2022" -A x64
cmake --build build/postprocessing-benchmark --config Release
$env:PATH = "$PWD\build\cuda\Release\bin;" + $env:PATH
build/postprocessing-benchmark/Release/postprocessing_benchmark.exe examples/ibeamnet/packages/forward.ibm examples/ibeamnet/evaluate/runs/postprocessing_20261127_sequential/network_outputs.bin NEW_OUTPUT_DIRECTORY
```

Create `NEW_OUTPUT_DIRECTORY` first to retain the original results. Input format:
two little-endian uint64 dimensions (spectra, channels), followed by row-major
float32 network output values. Recorded dimensions are 6 by 2,998. Other compatible
network outputs can be supplied in the same format. The benchmark loads metadata
from the supplied package, and requires `Rebin -> ExposureScale -> Pileup`.

## GPU diagnostic repeat (2026-11-29)

Set `IBEAMLAB_BENCHMARK_DIAGNOSTIC=1` to run the same executable in diagnostic
mode. This measures GPU reference and full prediction separately, with TF32
disabled and enabled in separate sessions. It uses 15 warmup calls per shape,
three rewarm calls before every timing block, seven randomized rounds (seed 2117),
and adaptive blocks targeting 0.35 seconds. All outputs are on the host before
timing stops. Reference mode still includes input packing, numerical transforms
and CPU/GPU transfers; it skips physical rebin/exposure/pileup processing and
should not be described as graph-only latency.

FP32 end-to-end rates increase through batches 8--256: 886, 1333, 1751, 2090,
2302, 2425 spectra/s. Reference-domain rates are 1303, 2404, 4091, 6432, 8896,
11114 spectra/s. At batches 64--256 the difference in amortized times is about
0.322--0.323 ms/spectrum, consistent with the independent sequential
postprocessing microbenchmark. Differences of separately measured medians are
diagnostic estimates, not direct instrumentation of a stage.

The first-run peak at 64 should not be treated as an established optimal batch
size. Warmup and measurement order changed together in the repeat; the experiment
does not identify a unique cause of the earlier anomaly.

## Hybrid CPU thread count

Hybrid mode accepts `IBEAMLAB_BENCHMARK_CPU_THREADS` (default 1) for each CPU
session's ONNX intra-op thread count. GPU sessions retain one host intra-op thread.
`IBEAMLAB_BENCHMARK_BATCH=128` restricts the hybrid run to batch 128; omitting it
retains all six batch sizes. The CPU-10 repeat is saved in
`../runs/inference_20261129_hybrid_cpu10_batch128/`. It changes only the CPU
session thread count relative to the earlier hybrid experiment: worker placement
and the ONNX Runtime 1.25 / CUDA 12 environment remain unchanged. It does not
reproduce AutoNRA's processor-group placement or its newer runtime.

## Selected paper configuration (2026-11-29)

Hybrid mode also accepts `IBEAMLAB_BENCHMARK_GPUS` (default 8). The selected
paper run sets this to 12, CPU threads to 4, and batch to 128. Results are in
`../runs/inference_20261129_hybrid_12gpu_cpu4_batch128/`: median aggregate
17,461 spectra/s, range 17,261--17,801 across seven randomized timing blocks.
The 12 GPU sessions share one RTX A4000; they are not twelve physical GPUs.
Hybrid mode additionally measures one active GPU or CPU worker, with all other
sessions resident. Single-instance paper values instead use the isolated run below.

`graph_benchmark` compiles the native `session.cpp` implementation into an
isolated benchmark. It accepts the same three arguments as `inference_benchmark`,
loads the same DLL search directories, and runs separate CPU-four-thread and GPU
sessions at batch 128. Raw ONNX inputs are prepacked elemental areal densities
scaled by 0.0001. Graph timing includes synchronous host/device transfers and
the native finiteness check; it excludes input packing and all transforms.
Complete single-instance predictions are measured separately with no other
resident sessions. Results and extracted ONNX graph are in
`../runs/inference_20261129_graph_cpu4_batch128/`. Nested ONNX graph initializers
contain 5,463,021 learned scalar parameters (21,852,084 FP32 bytes); the graph is
21,863,346 bytes. The postprocessing row in the paper uses the separate sequential
packaged-grid reference microbenchmark, not subtraction of measured medians.

## Runtime GPU memory sweep

Set `IBEAMLAB_BENCHMARK_MEMORY=1` with hybrid mode, batch 128, four CPU
threads, and the desired `IBEAMLAB_BENCHMARK_GPUS`. Memory mode warms each
new session five times at the requested batch size (without the ordinary initial
batch-256 call), records NVML device-wide used/free bytes before any session and
after each warmup, then records seven combined-throughput blocks. Four CPU
sessions remain fixed. Every stage also records snapshots after measured blocks.
The GPU memory query is device-wide because per-process memory is unavailable
under this system's WDDM driver; baseline subtraction estimates the benchmark's
increment, including shared context and runtime allocations. Other GPU applications
remain open, so these are approximate attribution estimates, not exclusive-process
allocation measurements or continuously sampled instantaneous peaks.

Session creation stops if less than 1.5 GiB is free before the next allocation.
Runs beyond 28 GPU sessions would reuse logical CPUs for host workers; their
throughput would not preserve the distinct-core placement of smaller runs.
Results are saved as `../runs/memory_20261129_gpuN_cpu4_batch128/`; run
`python examples/ibeamnet/evaluate/benchmark_postprocessing/summarize_memory.py`
from the repository root to produce summary and session-increment CSV/JSON files.

## SIMNRA comparison

Set `IBEAMLAB_BENCHMARK_SIMNRA` to the absolute reference-project path to run
64 and 128 SIMNRA COM workers, sequentially, through the same native executable.
Each worker owns one retained SIMNRA session; these are worker threads rather
than intra-operation threads in one simulator instance. This mode leaves the
benchmark's main thread unpinned and uses the same first 128 eight-layer sample
inputs, reference measurement calibration, exposure, and 20% dead time as the
single-instance inference benchmark. The reference enables pileup. Fast
calculation, multithreaded COM apartments, and topology reuse are enabled.
Three batch calls warm each worker pool, followed by a probe and seven timing
blocks targeting at least one batch (approximately one second when feasible).
Loading and initialization are excluded; simulation, result construction and
basic output validation are included. Results are in
`../runs/simnra_20261201_workers64_128_batch128/`.
