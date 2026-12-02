"""Fixed-batch native scan using automatic graph selection in the dual-graph package."""
from pathlib import Path
import csv,json,os,random,subprocess,statistics,time
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'examples/ibeamnet/evaluate/runs/inference_variants_20261202'
OUT.mkdir(exist_ok=True)
EXE=ROOT/'build/variant-benchmark/Release/variant_benchmark.exe'
PACKAGE=ROOT/'examples/ibeamnet/packages/forward_variants.ibm'
SAMPLES=ROOT/'examples/ibeamnet/evaluate/runs/inference_20261127_batches/samples.bin'
ENV=os.environ.copy()
dirs=[str(p.parent) for p in (ROOT/'build/benchmark-cuda12-runtime').rglob('*.dll')]+['C:/Program Files/NVIDIA/CUDNN/v9.26/bin/12.9/x64']
ENV['PATH']=';'.join(dict.fromkeys(dirs))+';'+ENV['PATH']

def run(cpus,gpus,threads=1,scope='full',stage='scan',seconds=1,blocks=2,warmup=3,placement='groups',initialization='serial'):
 name=f'{stage}_c{cpus}_g{gpus}_t{threads}_{scope}'+('' if placement=='groups' else '_'+placement)
 env=ENV.copy();env['IBEAMLAB_BENCH_PLACEMENT']=placement
 if initialization=='serial':env['IBEAMLAB_BENCH_SERIAL_INIT']='1'
 else:env.pop('IBEAMLAB_BENCH_SERIAL_INIT',None)
 output=OUT/(name+'.csv');log=OUT/(name+'.log')
 if output.exists() and output.stat().st_size>100:
  rows=list(csv.DictReader(output.open()))
  if len(rows)==blocks:return summarize(name,rows)
 with log.open('w') as stream:
  p=subprocess.run([str(EXE),str(PACKAGE),str(SAMPLES),str(cpus),str(gpus),str(threads),scope,str(output),str(seconds),str(blocks),str(warmup)],env=env,stdout=stream,stderr=stream)
 if p.returncode==3:
  print(name,'SKIPPED: GPU memory reserve',flush=True);return None
 if p.returncode:raise RuntimeError(f'{name} failed: {log.read_text(errors="replace")[-1600:]}')
 rows=list(csv.DictReader(output.open()));r=summarize(name,rows)
 print(name,round(r['median_spectra_s']),f"CPU {r['cpu_percent']:.1f}%",flush=True)
 return r

def summarize(name,rows):
 keys=['spectra_s','cpu_spectra_s','gpu_spectra_s','cpu_percent','gpu_extra_bytes']
 r={k:statistics.median(float(x[k]) for x in rows) for k in keys};r['median_spectra_s']=r.pop('spectra_s')
 r.update(initialization=rows[0].get('initialization','historical'),placement=rows[0].get('placement','groups'),name=name,cpus=int(rows[0]['cpus']),gpus=int(rows[0]['gpus']),cpu_threads=int(rows[0]['cpu_threads']),scope=rows[0]['scope'],blocks=len(rows),minimum_spectra_s=min(float(x['spectra_s']) for x in rows),maximum_spectra_s=max(float(x['spectra_s']) for x in rows));return r

if __name__=='__main__':
 cases=[(c,0,1) for c in [1,4,8,16,24,32,48,64,80,96,112,128]]
 cases += [(c,0,t) for c in [1,4,16,24] for t in [2,4]]
 cases += [(0,g,1) for g in [1,4,8,12,16,20,24]]
 random.Random(261202).shuffle(cases)
 results=[]
 for c,g,t in cases:
  v=run(c,g,t)
  if v:results.append(v)
 (OUT/'scan_baselines.json').write_text(json.dumps(results,indent=2))
 print('CPU/GPU baseline scan complete',flush=True)
