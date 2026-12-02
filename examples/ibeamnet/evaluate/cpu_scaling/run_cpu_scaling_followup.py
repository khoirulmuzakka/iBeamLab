import os,subprocess,csv,statistics
from pathlib import Path
root=Path.cwd();out=root/'examples/ibeamnet/evaluate/runs/cpu_scaling_20261202';exe=root/'build/cpu-scaling/Release/cpu_scaling.exe';pkg=root/'examples/ibeamnet/packages/forward.ibm';samples=root/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
cases=[(1,4,0,128,'graph'),(4,4,0,32,'full'),(24,4,0,32,'full'),(24,1,1,32,'full'),(24,2,1,32,'full'),(24,1,1,16,'full'),(24,1,1,64,'full'),(8,1,1,32,'full'),(12,1,1,32,'full'),(24,1,1,128,'graph')]
for w,t,ns,b,scope in cases:
 env=os.environ.copy();env.pop('CPU_DIAG_NO_SPIN',None);env['CPU_DIAG_BATCH']=str(b)
 if ns:env['CPU_DIAG_NO_SPIN']='1'
 name=f'w{w}_t{t}_ns{ns}_spread_{scope}_b{b}';p=out/(name+'.csv')
 if w==1:env['CPU_DIAG_PROFILE']=str(out/'profile_single')
 subprocess.run([str(exe),str(pkg),str(samples),str(w),str(t),'spread',scope,str(p),'1.5'],env=env,check=True)
 rows=list(csv.DictReader(p.open()));result={k:round(statistics.median(float(r[k]) for r in rows),2) for k in ['spectra_s','cpu_percent','graph_wall_per_batch_ms','other_wall_per_batch_ms']};print(name,result,flush=True)
