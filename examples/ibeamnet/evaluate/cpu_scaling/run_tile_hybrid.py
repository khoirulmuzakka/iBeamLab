import os,subprocess,csv,statistics
from pathlib import Path
root=Path.cwd();out=root/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202';exe=root/'build/cpu-scaling/Release/cpu_scaling.exe';pkg=root/'examples/ibeamnet/packages/forward.ibm';samples=root/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
dll_dirs=[str(p.parent) for p in (root/'build/benchmark-cuda12-runtime').rglob('*.dll')]+['C:/Program Files/NVIDIA/CUDNN/v9.26/bin/12.9/x64']
for cpus,threads,tile in [(4,4,0),(24,1,1),(48,1,1),(64,1,1)]:
 env=os.environ.copy();env['PATH']=';'.join(dict.fromkeys(dll_dirs))+';'+env['PATH'];env['CPU_DIAG_GPUS']='12';env.pop('CPU_DIAG_GRAPH',None);env.pop('CPU_DIAG_NO_SPIN',None)
 if tile:env['CPU_DIAG_GRAPH']=str(out/'refiner_tile1.onnx');env['CPU_DIAG_NO_SPIN']='1'
 name=f'hybrid_g12_c{cpus}_t{threads}_tile{tile}';p=out/(name+'.csv')
 subprocess.run([str(exe),str(pkg),str(samples),str(cpus),str(threads),'spread','full',str(p),'3'],env=env,check=True)
 rows=list(csv.DictReader(p.open()));print(name,{k:round(statistics.median(float(r[k]) for r in rows),2) for k in ['spectra_s','cpu_percent','cpu_spectra_s','gpu_spectra_s']},flush=True)
