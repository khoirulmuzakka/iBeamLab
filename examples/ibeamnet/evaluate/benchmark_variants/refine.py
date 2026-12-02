"""Refine instance counts and compare worker placement policies."""
from run import *
if __name__=='__main__':
 base=json.loads((OUT/'hybrid_scan.json').read_text());best=max(base,key=lambda x:x['median_spectra_s']);c,g=best['cpus'],best['gpus']
 cases={(cc,gg,'groups') for cc in [max(1,c-8),c,min(128,c+8)] for gg in [max(1,g-2),g,min(24,g+2)]}
 cases.update((cc,gg,'physical') for cc,gg in [(48,12),(48,16),(56,8),(56,12),(64,8),(c,g)])
 cases.update((cc,g,'backend') for cc in [32,c])
 cases=sorted(cases);random.Random(261204).shuffle(cases);results=[]
 for cc,gg,p in cases:
  value=run(cc,gg,stage='refine',seconds=2,blocks=3,warmup=5,placement=p)
  if value:results.append(value)
  (OUT/'refined_scan.json').write_text(json.dumps(results,indent=2))
 print('Refinement complete',flush=True)
