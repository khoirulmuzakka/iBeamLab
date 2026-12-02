import os,subprocess,csv,statistics,json
from pathlib import Path
r=Path.cwd();out=r/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202';exe=r/'build/cpu-scaling/Release/cpu_scaling_native.exe';samples=r/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin';env=os.environ.copy();dirs=[str(p.parent) for p in (r/'build/benchmark-cuda12-runtime').rglob('*.dll')]+['C:/Program Files/NVIDIA/CUDNN/v9.26/bin/12.9/x64'];env['PATH']=';'.join(dict.fromkeys(dirs))+';'+env['PATH'];env['CPU_DIAG_GPUS']='1'
for k in ['CPU_DIAG_GRAPH','CPU_DIAG_NO_SPIN','CPU_DIAG_OUTPUT','CPU_DIAG_BATCH']:env.pop(k,None)
results={}
for name,pkg in [('original',r/'examples/ibeamnet/packages/forward.ibm'),('tiled',out/'forward_cpu_tiled.ibm')]:
 p=out/f'gpu_single_{name}.csv';env['CPU_DIAG_OUTPUT']=str(out/f'gpu_single_{name}.bin')
 with (out/f'gpu_single_{name}.log').open('w') as log:subprocess.run([str(exe),str(pkg),str(samples),'0','1','spread','full',str(p),'2'],env=env,check=True,stdout=log,stderr=log)
 rows=list(csv.DictReader(p.open()));results[name]=statistics.median(float(x['spectra_s']) for x in rows);print(name,round(results[name]),flush=True)
from array import array
a=array('d');a.frombytes((out/'gpu_single_original.bin').read_bytes());b=array('d');b.frombytes((out/'gpu_single_tiled.bin').read_bytes());assert len(a)==len(b);results['relative_l1']=sum(abs(x-y) for x,y in zip(a,b))/sum(abs(x) for x in a);print('relative L1',results['relative_l1'],flush=True)
(out/'gpu_comparison.json').write_text(json.dumps(results,indent=2))
