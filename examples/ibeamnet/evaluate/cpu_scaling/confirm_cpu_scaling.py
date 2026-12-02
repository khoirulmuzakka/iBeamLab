import os,subprocess,csv,statistics
from pathlib import Path
root=Path.cwd();out=root/'examples/ibeamnet/evaluate/runs/cpu_scaling_20261202';exe=root/'build/cpu-scaling/Release/cpu_scaling.exe';pkg=root/'examples/ibeamnet/packages/forward.ibm';samples=root/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
for w,t,ns in [(4,4,0),(24,4,0),(24,1,1)]:
 env=os.environ.copy();env.pop('CPU_DIAG_NO_SPIN',None)
 if ns:env['CPU_DIAG_NO_SPIN']='1'
 name=f'confirm_w{w}_t{t}_ns{ns}';p=out/(name+'.csv');env['CPU_DIAG_OUTPUT']=str(out/(name+'.bin'))
 subprocess.run([str(exe),str(pkg),str(samples),str(w),str(t),'spread','full',str(p),'4'],env=env,check=True)
 rows=list(csv.DictReader(p.open()));print(name,{k:round(statistics.median(float(r[k]) for r in rows),2) for k in ['spectra_s','cpu_percent']},flush=True)
from array import array
import json
ref=array('d');ref.frombytes((out/'confirm_w4_t4_ns0.bin').read_bytes());errors={}
for p in out.glob('confirm*.bin'):
 v=array('d');v.frombytes(p.read_bytes());assert len(v)==len(ref);errors[p.stem]=sum(abs(a-b) for a,b in zip(ref,v))/sum(abs(x) for x in ref)
print('agreement',errors,flush=True);(out/'agreement.json').write_text(json.dumps(errors,indent=2))
