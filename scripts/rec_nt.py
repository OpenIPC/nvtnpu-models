"""rec_nt.py <lpr_rec.onnx> <out.onnx>: the plate recognizer as the NT9856x runs it: one half.

lpr_rec cuts its 64-row input into a top and a bottom 32-row half, runs the
same layers over each and joins the two along the width, then a 1x1
convolution (proj). Both halves run the same arithmetic, and a 1x1
convolution works column by column, so the network here is one half with
that last convolution on it: the caller runs it on each half and joins the
outputs. feat is made by an identity 1x1 convolution, so the tensor proj is
made from stays 8-bit inside the network while feat comes out 16-bit.
"""
import sys
import numpy as np
import onnx
import onnxsim
from onnx import helper, numpy_helper as nh

src, dst = sys.argv[1:3]
m, ok = onnxsim.simplify(onnx.load(src))
assert ok
g = m.graph
init = {i.name: nh.to_array(i) for i in g.initializer}
slices = [n for n in g.node if n.op_type == 'Slice']
top = next(n for n in slices if int(init[n.input[1]][0]) == 0)
concat = next(n for n in g.node if n.op_type == 'Concat')
last = next(n for n in g.node if n.op_type == 'Conv' and n.input[0] == concat.output[0])
feat_in = concat.input[0]                      # the top half's last ReLU
# the top half: everything between the slice's output and feat_in
prod = {o: n for n in g.node for o in n.output}
keep, todo = [], [feat_in]
seen = set()
while todo:
    t = todo.pop()
    if t in seen or t == top.output[0] or t in init:
        continue
    seen.add(t)
    n = prod[t]
    keep.append(n)
    todo.extend(i for i in n.input if i)
order = [n for n in g.node if n in keep]
for n in order:
    n.input[:] = ['image' if i == top.output[0] else i for i in n.input]
C = init[last.input[1]].shape[1]
eye = np.eye(C, dtype=np.float32).reshape(C, C, 1, 1)
nodes = order + [
    helper.make_node('Conv', [feat_in, 'feat_eye'], ['feat'], kernel_shape=[1, 1], name='feat'),
    helper.make_node('Conv', [feat_in] + list(last.input[1:]), ['proj'], kernel_shape=[1, 1], name='proj'),
]
used = {i for n in nodes for i in n.input}
inits = [i for i in g.initializer if i.name in used] + [nh.from_array(eye, 'feat_eye')]
H, W = 32, int(g.input[0].type.tensor_type.shape.dim[3].dim_value)
graph = helper.make_graph(nodes, 'lpr_rec_nt', [helper.make_tensor_value_info('image', onnx.TensorProto.FLOAT, [1, 3, H, W])],
                          [helper.make_tensor_value_info('feat', onnx.TensorProto.FLOAT, [1, C, 1, W]),
                           helper.make_tensor_value_info('proj', onnx.TensorProto.FLOAT, [1, init[last.input[1]].shape[0], 1, W])], inits)
out = helper.make_model(graph, opset_imports=m.opset_import, ir_version=m.ir_version)
out, ok = onnxsim.simplify(out)
assert ok
onnx.save(out, dst)

# the same arithmetic: both halves through this, joined, against the original
import onnxruntime as ort
x = np.random.default_rng(1).uniform(-1, 1, (1, 3, 2 * H, W)).astype(np.float32)
a = ort.InferenceSession(src).run(None, {g.input[0].name: x})
b = ort.InferenceSession(dst)
h = [b.run(None, {'image': x[:, :, k * H:(k + 1) * H]}) for k in range(2)]
names = [o.name for o in ort.InferenceSession(src).get_outputs()]
for k, name in enumerate(names):
    j = np.concatenate([h[0][k], h[1][k]], axis=3)
    err = np.abs(j - a[k]).max() / (np.abs(a[k]).max() + 1e-12)
    print(name, j.shape, 'max diff %.2e of its range' % err)
    assert j.shape == a[k].shape and err < 1e-4, ('the halves are not the recognizer', name, err)
