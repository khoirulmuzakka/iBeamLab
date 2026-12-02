import os,subprocess,csv,statistics
from pathlib import Path
r=Path.cwd();out=r/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202';exe=r/'build/cpu-scaling/Release/cpu_scaling_native.exe';samples=r/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin';env=os.environ.copy();dirs=[str(p.parent) for p in (r/'build/benchmark-cuda12-runtime').rglob('*.dll')]+['C:/Program Files/NVIDIA/CUDNN/v9.26/bin/12.9/x64'];env['PATH']=';'.join(dict.fromkeys(dirs))+';'+env['PATH'];env['CPU_DIAG_GPUS']='12'
p=out/'native_c4_g12_t4_tile0.csv'
with (out/'native_c4_g12_t4_tile0.log').open('w') as log:subprocess.run([str(exe),str(r/'examples/ibeamnet/packages/forward.ibm'),str(samples),'4','4','spread','full',str(p),'4'],env=env,check=True,stdout=log,stderr=log)
rows=list(csv.DictReader(p.open()));print('Native hybrid baseline',round(statistics.median(float(x['spectra_s']) for x in rows)),flush=True)
env['CPU_DIAG_GPUS']='0';env['CPU_DIAG_OUTPUT']=str(out/'packaged_smoke.bin');subprocess.run([str(exe),str(out/'forward_cpu_tiled.ibm'),str(samples),'1','1','spread','full',str(out/'packaged_smoke.csv'),'.2'],env=env,check=True)
print('CPU candidate package loads and predicts through production DLL',flush=True)
