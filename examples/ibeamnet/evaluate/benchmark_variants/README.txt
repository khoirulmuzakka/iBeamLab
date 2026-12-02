Dual-graph throughput benchmark (batch 128, Windows x64)

Build the updated native runtime first, then:
cmake -S examples/ibeamnet/evaluate/benchmark_variants -B build/variant-benchmark
cmake --build build/variant-benchmark --config Release --parallel 8

NATIVE_BUILD defaults to build/graph-variants; override it at configuration if
using another native build. No installed DLLs are replaced.

Run sequentially from the repository root on an idle machine:
python examples/ibeamnet/evaluate/benchmark_variants/run.py
python examples/ibeamnet/evaluate/benchmark_variants/scan_hybrid.py
python examples/ibeamnet/evaluate/benchmark_variants/refine.py
python examples/ibeamnet/evaluate/benchmark_variants/balanced.py
python examples/ibeamnet/evaluate/benchmark_variants/confirm.py

The runners use the current dual-graph package, existing benchmark input samples,
and local CUDA 12 runtime paths. Set OUT in run.py to a fresh directory to preserve
archived measurements. Complete existing CSVs are reused when resuming.
CUDA workers always select the default graph. CPU workers use automatic graph
selection; one thread selects cpu_tiled and multiple threads select default.
Construction, input-file I/O and numerical agreement checks are outside timing.

Executable arguments:
package samples.bin cpu_instances gpu_instances cpu_threads scope csv seconds blocks warmup
scope is full or graph. Graph times the native Session execution including host
transfers and finite-output checks; full uses the uninstrumented ForwardModel DLL.
Workers run independently until a common deadline; all in-flight batches finish,
and both their spectra and drain time are included. Results are medians of block
throughputs. Each warmup call processes one complete 128-spectrum batch per worker.

GPU session initialization is serial with an NVML memory-reserve guard. CPU
initialization is serial when IBEAMLAB_BENCH_SERIAL_INIT is set. Subsequent warmup
calls run concurrently and finish before measurement. Some early coarse runs used
parallel CPU initialization; their provenance is retained separately. The paper
uses the final seven-block confirmation stage.

IBEAMLAB_BENCH_PLACEMENT controls caller affinity:
groups: alternate caller processor groups with full masks;
backend: CPU callers in the last group, GPU callers in the first;
physical: primary logical processor of each physical core, then siblings;
gpu_reserved: CPU callers use separate physical cores; GPU callers use primary
and sibling logical processors of the remaining cores. This last policy targets
the measured 64-core/128-thread machine with two logical processors per core.

CPU thread-pool threads are not individually pinned. The selected one-thread CPU
and CUDA configurations have no additional intra-op workers. A single-instance
postprocessing run uses the existing native kernel benchmark on the packaged
reference grid. Its environment switch IBEAMLAB_POSTPROCESS_REFERENCE_ONLY=1
limits that benchmark to the acquisition used in this comparison.

Raw CSVs, logs and summary JSON are under:
examples/ibeamnet/evaluate/runs/inference_variants_20261202
