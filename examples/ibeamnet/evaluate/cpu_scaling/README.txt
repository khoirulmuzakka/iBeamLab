CPU inference scaling diagnostics (Windows/MSVC)

These tools benchmark the current inference implementation without replacing
production DLLs or changing application settings. Configure from the repository
root after the normal CUDA Release library build exists:

cmake -S examples/ibeamnet/evaluate/cpu_scaling -B build/cpu-scaling
cmake --build build/cpu-scaling --config Release --parallel 8

Run from the repository root, sequentially on an idle machine:
python examples/ibeamnet/evaluate/cpu_scaling/run_cpu_scaling.py
python examples/ibeamnet/evaluate/cpu_scaling/run_cpu_scaling_followup.py
python examples/ibeamnet/evaluate/cpu_scaling/confirm_cpu_scaling.py
build/cpu-scaling/Release/memory_bandwidth.exe

The archived runners use the existing paper samples and write named CSVs under
examples/ibeamnet/evaluate/runs/cpu_scaling_20261202. Change their output path
before collecting a new run to preserve these archived measurements.

The executable arguments are:
package samples.bin workers threads placement scope output.csv seconds
Placement: spread, group0, or os. This controls caller placement, not explicit
placement of all ORT pool threads. Scope: full, graph, or reference.
Each case has three timed blocks after three warmup calls in every worker.
The confirmation runner compares all 128 returned spectra across configurations.

Experiment-only environment settings:
CPU_DIAG_NO_SPIN=1 disables ONNX intra/inter-op spinning.
CPU_DIAG_BATCH=32 changes spectra per call (default 128, inputs contain 256).
CPU_DIAG_PROFILE=<absolute-prefix> enables ONNX node profiling; use one worker.
CPU_DIAG_OUTPUT=<absolute-file> saves worker 0 full spectra after warmup.

CMake generates an instrumented session.cpp in the build directory. It compiles
that copy plus the existing models.cpp and options.cpp into the diagnostic
executable; other library functions use the existing Release DLL. The production
source and installed applications are not patched. Diagnostic DLL copies reside
only beside this executable. Source/runtime hashes are in the result protocol.

For conclusions, raw measurements and limitations see:
../runs/cpu_scaling_20261202/investigation_report.txt

CPU refiner optimization follow-up
See ../runs/cpu_optimization_20261202/investigation_report.txt for the tiled
refiner candidate and production-DLL confirmation. The candidate is CPU-specific.
CPU_DIAG_GRAPH selects a diagnostic ONNX graph for CPU workers only.
CPU_DIAG_GPUS adds CUDA workers, which retain the original graph.
CPU_DIAG_EXPORT writes the original embedded graph; CPU_DIAG_PACKAGE_OUT writes
a derived package and refuses overwrite. cpu_scaling_native imports ForwardModel
from the production DLL; graph-stage timers are zero for that full-prediction
path and CPU_DIAG_NO_SPIN does not alter its internal session configuration.
Do not run timing scripts concurrently. Keep archived outputs when rerunning.
