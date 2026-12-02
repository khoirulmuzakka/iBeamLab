import onnxruntime as rt,numpy as np,time,json
from pathlib import Path
root=Path.cwd();out=root/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202';source=root/'examples/ibeamnet/evaluate/runs/inference_20261129_graph_cpu4_batch128/model.onnx'
opts=rt.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
ref=rt.InferenceSession(str(source),opts);rng=np.random.default_rng(42);name=ref.get_inputs()[0].name
inputs=[rng.uniform(0,.5,(b,l,13)).astype('f') for b,l in [(1,1),(7,4),(9,8),(31,13),(128,8),(129,20)]]
targets=[ref.run(None,{name:x})[0] for x in inputs]
results={}
for tile in [1,4,8,16,32]:
 s=rt.InferenceSession(str(out/f'refiner_tile{tile}.onnx'),opts);errors=[]
 for x,y in zip(inputs,targets):
  pred=s.run(None,{name:x})[0];err=float(np.abs(pred-y).sum()/np.abs(y).sum());assert err<1e-5,err;errors.append(err)
 x=inputs[4];s.run(None,{name:x});start=time.perf_counter()
 for _ in range(5):s.run(None,{name:x})
 results[str(tile)]={'relative_l1_by_shape':errors,'single_thread_graph_spectra_s':128*5/(time.perf_counter()-start)};print(tile,results[str(tile)],flush=True)
(out/'python_screening.json').write_text(json.dumps(results,indent=2))
