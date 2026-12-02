"""Validate the CPU tiled refiner without changing the source model package."""
from pathlib import Path
import json
from array import array
import onnx
import onnxruntime as rt
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202'

def main():
 original=onnx.load(OUT/'original_from_package.onnx');candidate=onnx.load(OUT/'refiner_tile1.onnx')
 a={i.name:i.SerializeToString() for i in original.graph.initializer};b={i.name:i.SerializeToString() for i in candidate.graph.initializer};assert a==b
 options=rt.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
 ref=rt.InferenceSession(original.SerializeToString(),options);test=rt.InferenceSession(candidate.SerializeToString(),options);name=ref.get_inputs()[0].name
 rng=np.random.default_rng(20261202);checks=[]
 for batch,layers in [(1,1),(3,2),(7,4),(9,6),(16,8),(31,10),(64,13),(128,16),(129,20),(256,8)]:
  x=np.exp(rng.uniform(np.log(1e-8),np.log(10),size=(batch,layers,13))).astype('f');x[rng.random(x.shape)<.6]=0
  for mode in ['sparse','zeros']:
   if mode=='zeros':x=np.zeros_like(x)
   y=ref.run(None,{name:x})[0];z=test.run(None,{name:x})[0];err=float(np.abs(z-y).sum()/max(np.abs(y).sum(),1e-30));assert err<1e-6
   checks.append({'batch':batch,'layers':layers,'mode':mode,'relative_l1':err,'maximum_absolute_error':float(np.abs(z-y).max())})
 (OUT/'graph_validation.json').write_text(json.dumps({'identical_initializers':True,'python_onnxruntime':rt.__version__,'cases':checks},indent=2))
 ref=array('d');ref.frombytes((ROOT/'examples/ibeamnet/evaluate/runs/cpu_scaling_20261202/confirm_w4_t4_ns0.bin').read_bytes());errors={}
 for p in list(OUT.glob('native*.bin'))+list(OUT.glob('tiled*.bin'))+list(OUT.glob('packaged_smoke.bin')):
  values=array('d');values.frombytes(p.read_bytes());assert len(values)==len(ref);err=sum(abs(a-b) for a,b in zip(ref,values))/sum(abs(x) for x in ref);assert err<1e-6;errors[p.name]=err
 (OUT/'all_full_prediction_agreement.json').write_text(json.dumps(errors,indent=2))
 print(f'Validated {len(checks)} graph cases and {len(errors)} full-spectrum comparisons; unchanged learned weights.')
if __name__=='__main__':main()
