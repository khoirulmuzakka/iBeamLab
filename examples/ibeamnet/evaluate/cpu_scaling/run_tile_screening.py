import os,subprocess,csv,statistics
from pathlib import Path
root=Path.cwd();out=root/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202';exe=root/'build/cpu-scaling/Release/cpu_scaling.exe';pkg=root/'examples/ibeamnet/packages/forward.ibm';samples=root/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
for tile in [0,1,4,8,16,32]:
 env=os.environ.copy();env['CPU_DIAG_NO_SPIN']='1';env.pop('CPU_DIAG_GRAPH',None)
 if tile:env['CPU_DIAG_GRAPH']=str(out/f'refiner_tile{tile}.onnx')
 p=out/f'tile{tile}_w24_t1.csv'
 subprocess.run([str(exe),str(pkg),str(samples),'24','1','spread','full',str(p),'2'],env=env,check=True)
 rows=list(csv.DictReader(p.open()));print(tile,{k:round(statistics.median(float(r[k]) for r in rows),2) for k in ['spectra_s','cpu_percent','graph_wall_per_batch_ms']},flush=True)
