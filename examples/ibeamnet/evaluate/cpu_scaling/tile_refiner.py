"""CPU experiment: tile only the spectral refiner, preserving all learned weights."""
from pathlib import Path
import copy
import onnx
from onnx import helper as h, TensorProto as T
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'examples/ibeamnet/evaluate/runs/cpu_optimization_20261202'
SOURCE=ROOT/'examples/ibeamnet/evaluate/runs/inference_20261129_graph_cpu4_batch128/model.onnx'

def tiled(tile):
 m=onnx.load(SOURCE); nodes=list(m.graph.node)
 indices=[i for i,n in enumerate(nodes) if '/refiner/' in n.name]
 assert indices==list(range(min(indices),max(indices)+1))
 first,last=min(indices),max(indices);sub=copy.deepcopy(nodes[first:last+1]);coarse=nodes[first+1].input[0];output=sub[-1].output[0]
 init={x.name for x in m.graph.initializer};mapping={coarse:'cpu_tile/input'}
 for n in sub:
  for v in n.output:mapping[v]='cpu_tile/'+v
 for n in sub:
  n.name='cpu_tile/'+n.name
  for j,v in enumerate(n.input):n.input[j]=mapping.get(v,v)
  for j,v in enumerate(n.output):n.output[j]=mapping[v]
 body=h.make_graph(sub,'cpu_refiner_tile',[h.make_tensor_value_info(mapping[coarse],T.FLOAT,[tile,2998])],[h.make_tensor_value_info(mapping[output],T.FLOAT,[tile,2998])])
 def const(name,values):return h.make_node('Constant',[],[name],value=h.make_tensor(name,T.INT64,[len(values)],values))
 ns=[const('cpu_tile/zero',[0]),const('cpu_tile/zero2',[0,0]),const('cpu_tile/tile',[tile]),const('cpu_tile/round',[tile-1]),const('cpu_tile/shape',[-1,tile,2998]),const('cpu_tile/flat',[-1,2998]),const('cpu_tile/axes',[0]),const('cpu_tile/start',[0]),
 h.make_node('Shape',[coarse],['cpu_tile/full_shape']),h.make_node('Gather',['cpu_tile/full_shape','cpu_tile/zero'],['cpu_tile/batch'],axis=0),
 h.make_node('Add',['cpu_tile/batch','cpu_tile/round'],['cpu_tile/rounded']),h.make_node('Div',['cpu_tile/rounded','cpu_tile/tile'],['cpu_tile/count']),h.make_node('Mul',['cpu_tile/count','cpu_tile/tile'],['cpu_tile/padded_batch']),h.make_node('Sub',['cpu_tile/padded_batch','cpu_tile/batch'],['cpu_tile/padding']),
 h.make_node('Concat',['cpu_tile/zero2','cpu_tile/padding','cpu_tile/zero'],['cpu_tile/pads'],axis=0),h.make_node('Pad',[coarse,'cpu_tile/pads'],['cpu_tile/padded'],mode='constant'),h.make_node('Reshape',['cpu_tile/padded','cpu_tile/shape'],['cpu_tile/tiles']),
 h.make_node('Scan',['cpu_tile/tiles'],['cpu_tile/scan'],body=body,num_scan_inputs=1),h.make_node('Reshape',['cpu_tile/scan','cpu_tile/flat'],['cpu_tile/uncropped']),h.make_node('Slice',['cpu_tile/uncropped','cpu_tile/start','cpu_tile/batch','cpu_tile/axes'],[output])]
 del m.graph.node[:];m.graph.node.extend(nodes[:first]+ns+nodes[last+1:]);onnx.checker.check_model(m)
 return m
if __name__=='__main__':
 OUT.mkdir(exist_ok=True)
 for tile in [1,4,8,16,32]:
  p=OUT/f'refiner_tile{tile}.onnx';onnx.save(tiled(tile),p);print(p.name)
