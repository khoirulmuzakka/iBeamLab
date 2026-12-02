"""Mixed CPU/GPU scan, following the baseline scan in run.py."""
from run import *
if __name__=='__main__':
 cases=[(c,g,1) for c in [32,48,64,80,96] for g in [4,8,12,16,20]]
 random.Random(261203).shuffle(cases)
 results=[]
 for c,g,t in cases:
  value=run(c,g,t,stage='hybrid_scan',seconds=1.5,blocks=2,warmup=4)
  if value:results.append(value)
  (OUT/'hybrid_scan.json').write_text(json.dumps(results,indent=2))
 print('Mixed scan complete',flush=True)
