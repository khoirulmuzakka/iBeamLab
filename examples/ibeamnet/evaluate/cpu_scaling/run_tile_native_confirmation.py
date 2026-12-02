import os,subprocess,csv,statistics
from pathlib import Path
root=Path.cwd();out=root/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202';exe=root/'build/cpu-scaling/Release/cpu_scaling_native.exe';pkg=root/'examples/ibeamnet/packages/forward.ibm';samples=root/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
dll_dirs=[str(p.parent) for p in (root/'build/benchmark-cuda12-runtime').rglob('*.dll')]+['C:/Program Files/NVIDIA/CUDNN/v9.26/bin/12.9/x64']
for cpus,threads,gpus,tile in [(24,4,0,0),(24,1,0,1),(64,1,0,1),(48,1,12,1)]:
 env=os.environ.copy();env['PATH']=';'.join(dict.fromkeys(dll_dirs))+';'+env['PATH'];env['CPU_DIAG_GPUS']=str(gpus);env.pop('CPU_DIAG_GRAPH',None)
 if tile:env['CPU_DIAG_GRAPH']=str(out/'refiner_tile1.onnx')
 name=f'native_c{cpus}_g{gpus}_t{threads}_tile{tile}';p=out/(name+'.csv');env['CPU_DIAG_OUTPUT']=str(out/(name+'.bin'))
 with (out/(name+'.log')).open('w') as log:
  subprocess.run([str(exe),str(pkg),str(samples),str(cpus),str(threads),'spread','full',str(p),'4'],env=env,check=True,stdout=log,stderr=log)
 rows=list(csv.DictReader(p.open()));print(name,{k:round(statistics.median(float(r[k]) for r in rows),2) for k in ['spectra_s','cpu_percent']},flush=True)
