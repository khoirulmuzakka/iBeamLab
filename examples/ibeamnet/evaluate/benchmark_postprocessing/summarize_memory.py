"""Summarize NVML device-wide snapshots and batch-128 throughput runs."""
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent.parent / "runs"
DEST = ROOT / "memory_20261129_summary"
DEST.mkdir(exist_ok=True)
summary = []
increments = []
for p in sorted(ROOT.glob("memory_20261129_gpu*_cpu4_batch128")):
    memory = list(csv.DictReader((p / "memory.csv").open()))
    baseline = int(memory[0]["used_bytes"])
    warmed = [r for r in memory if int(r["gpu_sessions"]) and not int(r["cpu_sessions"])]
    previous = baseline
    for r in warmed:
        used = int(r["used_bytes"])
        increments.append(dict(run=p.name, gpu_sessions=int(r["gpu_sessions"]),
                               used_mib=used / 2**20, additional_mib=(used-previous) / 2**20))
        previous = used
    complete = (p / "hybrid_metadata.json").exists()
    gpu_count = int(p.name.split("gpu")[1].split("_")[0])
    rates = []
    if (p / "hybrid.csv").exists():
        rates = [float(r["aggregate_spectra_per_second"]) for r in
                 csv.DictReader((p / "hybrid.csv").open())]
    summary.append(dict(gpu_sessions_requested=gpu_count, completed=complete,
                        warmed_gpu_sessions=len(warmed), baseline_mib=baseline/2**20,
                        warmed_used_mib=int(warmed[-1]["used_bytes"])/2**20,
                        warmed_increment_mib=(int(warmed[-1]["used_bytes"])-baseline)/2**20,
                        max_observed_used_mib=max(int(r["used_bytes"]) for r in memory)/2**20,
                        median_spectra_per_second=statistics.median(rates) if rates else None,
                        repetitions=len(rates)))
summary.sort(key=lambda r:r["gpu_sessions_requested"])
for name, rows in [("summary",summary),("session_increments",increments)]:
    (DEST / f"{name}.json").write_text(json.dumps(rows,indent=2))
    with (DEST / f"{name}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(json.dumps(summary,indent=2))
