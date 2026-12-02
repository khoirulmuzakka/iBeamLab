"""Seven-block confirmation of finalists and all single-instance table metrics."""
from run import *
if __name__=='__main__':
 refined=json.loads((OUT/'refined_scan.json').read_text())+json.loads((OUT/'balanced_scan.json').read_text())
 candidates=sorted(refined,key=lambda x:-x['median_spectra_s'])[:3]
 results=[]
 for value in candidates:
  result=run(value['cpus'],value['gpus'],stage='confirmation',seconds=5,blocks=7,warmup=12,placement=value['placement'])
  if result:results.append(result)
 run(4,12,threads=4,stage='baseline_confirmation',seconds=3,blocks=7,warmup=10,placement='physical')
 (OUT/'confirmed_configurations.json').write_text(json.dumps(results,indent=2))
 best=max(results,key=lambda x:x['median_spectra_s'])
 metrics=[]
 for cpus,gpus in [(1,0),(0,1)]:
  for scope in ['graph','full']:
   metrics.append(run(cpus,gpus,scope=scope,stage='single',seconds=2,blocks=7,warmup=15,placement=best['placement']))
 (OUT/'single_instance_metrics.json').write_text(json.dumps(metrics,indent=2))
 post=OUT/'postprocessing';post.mkdir(exist_ok=True)
 env=ENV.copy();env['IBEAMLAB_POSTPROCESS_REFERENCE_ONLY']='1'
 with (post/'benchmark.log').open('w') as stream:
  subprocess.run([str(ROOT/'build/variant-benchmark/Release/postprocessing_benchmark.exe'),str(PACKAGE),str(ROOT/'examples/ibeamnet/evaluate/runs/postprocessing_20261127_sequential/network_outputs.bin'),str(post)],env=env,stdout=stream,stderr=stream,check=True)
 (OUT/'selected_best.json').write_text(json.dumps(best,indent=2))
 print('Final table measurements complete; selected',best['cpus'],'CPU +',best['gpus'],'GPU',best['placement'],round(best['median_spectra_s']),flush=True)
