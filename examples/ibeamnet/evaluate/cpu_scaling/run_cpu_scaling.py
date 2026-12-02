import os,subprocess,csv,statistics,time,json
from pathlib import Path
root=Path.cwd(); out=root/'examples/ibeamnet/evaluate/runs/cpu_scaling_20261202';out.mkdir(exist_ok=True)
exe=root/'build/cpu-scaling/Release/cpu_scaling.exe';pkg=root/'examples/ibeamnet/packages/forward.ibm';samples=root/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
cases=[(4,4,0,'spread','full'),(24,4,0,'spread','full'),(4,4,1,'spread','full'),(24,4,1,'spread','full'),(24,1,1,'spread','full'),(24,4,0,'group0','full'),(24,4,1,'group0','full'),(4,4,0,'spread','graph'),(24,4,0,'spread','graph'),(24,4,1,'spread','graph')]
for w,t,ns,placement,scope in cases:
 env=os.environ.copy();env.pop('CPU_DIAG_NO_SPIN',None)
 if ns:env['CPU_DIAG_NO_SPIN']='1'
 name=f'w{w}_t{t}_ns{ns}_{placement}_{scope}';p=out/(name+'.csv')
 subprocess.run([str(exe),str(pkg),str(samples),str(w),str(t),placement,scope,str(p),'1.5'],env=env,check=True)
 rows=list(csv.DictReader(p.open()));result={k:round(statistics.median(float(r[k]) for r in rows),2) for k in ['spectra_s','cpu_percent','graph_wall_per_batch_ms','other_wall_per_batch_ms']}
 print(name,result,flush=True)
