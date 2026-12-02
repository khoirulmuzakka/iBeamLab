import os,subprocess,csv,statistics
from pathlib import Path
root=Path.cwd();out=root/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202';exe=root/'build/cpu-scaling/Release/cpu_scaling.exe';pkg=root/'examples/ibeamnet/packages/forward.ibm';samples=root/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
for w,t in [(4,1),(12,1),(24,1),(48,1),(64,1),(4,4),(24,4)]:
 env=os.environ.copy();env['CPU_DIAG_NO_SPIN']='1';env['CPU_DIAG_GRAPH']=str(out/'refiner_tile1.onnx');name=f'tiled_w{w}_t{t}';p=out/(name+'.csv');env['CPU_DIAG_OUTPUT']=str(out/(name+'.bin'))
 if w==4 and t==1:
  env['CPU_DIAG_EXPORT']=str(out/'original_from_package.onnx');env['CPU_DIAG_PACKAGE_OUT']=str(out/'forward_cpu_tiled.ibm')
 subprocess.run([str(exe),str(pkg),str(samples),str(w),str(t),'spread','full',str(p),'3'],env=env,check=True)
 rows=list(csv.DictReader(p.open()));print(name,{k:round(statistics.median(float(r[k]) for r in rows),2) for k in ['spectra_s','cpu_percent']},flush=True)
