"""Check balanced physical-core splits and GPU host-thread reservations."""
from run import *
if __name__=='__main__':
 cases=[(52,12,'physical'),(54,10,'physical'),(58,6,'physical'),(56,12,'gpu_reserved'),(56,16,'gpu_reserved'),(58,12,'gpu_reserved'),(58,16,'gpu_reserved'),(60,12,'gpu_reserved'),(60,16,'gpu_reserved')]
 random.Random(261205).shuffle(cases);results=[]
 for c,g,placement in cases:
  value=run(c,g,stage='balanced',seconds=2,blocks=3,warmup=6,placement=placement)
  if value:results.append(value)
  (OUT/'balanced_scan.json').write_text(json.dumps(results,indent=2))
 print('Balanced-core scan complete',flush=True)
