"""rec_nt.py <lpr_rec.onnx> <out.onnx>: the plate recognizer as the NT9856x runs it: whole, one
output pair a stream.

lpr_rec reads the 64-row crop as streams of 128 steps -- its top and bottom
32-row halves through the same layers, and for a model that reads the whole
plate too (lpr-world-v2), the crop averaged two rows into one through layers
of its own -- and joins them along the width, then a 1x1 convolution (proj).
The engine joins along the channels only, so here the join is left out: each
stream is two outputs, feat<k> and proj<k>, in the order the original joins
them, and the camera joins them (the same arithmetic: a 1x1 convolution works
column by column). The slices are views and the two-row average is the
engine's mean over rows (nvtc), so the network runs once a plate. feat<k> is
made by an identity 1x1 convolution, so the tensor proj<k> is made from stays
8-bit inside the network while feat<k> comes out 16-bit.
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
cat = next(n for n in g.node if n.op_type == 'Concat' and n.output[0] == 'feat')
assert next(a for a in cat.attribute if a.name == 'axis').i == 3, 'the streams are joined along the width'
proj = next(n for n in g.node if n.op_type == 'Conv' and n.input[0] == 'feat')
streams = list(cat.input)
C = init[proj.input[1]].shape[1]
eye = np.eye(C, dtype=np.float32).reshape(C, C, 1, 1)
keep = [n for n in g.node if n is not cat and n is not proj]
outs, vis = [], []
W = int(g.input[0].type.tensor_type.shape.dim[3].dim_value)
for k, s in enumerate(streams):
    keep.append(helper.make_node('Conv', [s, 'feat_eye'], [f'feat{k}'], kernel_shape=[1, 1], name=f'feat{k}'))
    keep.append(helper.make_node('Conv', [s] + list(proj.input[1:]), [f'proj{k}'], kernel_shape=[1, 1],
                                 name=f'proj{k}'))
    outs += [helper.make_tensor_value_info(f'feat{k}', onnx.TensorProto.FLOAT, [1, C, 1, W]),
             helper.make_tensor_value_info(f'proj{k}', onnx.TensorProto.FLOAT,
                                           [1, init[proj.input[1]].shape[0], 1, W])]
# The whole plate's stream averages the crop two rows into one (an AveragePool
# of 2x1 at stride 2x1), which the engine has no layer for: the same mean as a
# depthwise 3x3 convolution at stride (2, 1), its centre and the tap below it
# 0.5 -- row r of it is rows 2r and 2r + 1 -- the kind of layer the recognizer
# is made of already. 0.5 is exact in the engine's weights.
# The engine reads a layer's weights in 64-bit words (12 bits each): three
# channels' 3x3 taps are 972 bits, so the mean has PAIR_CO outputs, the ones
# past the input's zero, and the layer after it zero weights for them.
PAIR_CO = 16
pair = []
for k, n in enumerate(keep):
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    if n.op_type == 'AveragePool' and list(a['kernel_shape']) == [2, 1]:
        assert list(a.get('strides', [2, 1])) == [2, 1] and not any(a.get('pads', [0] * 4)), a
        c = int(g.input[0].type.tensor_type.shape.dim[1].dim_value) if n.input[0] == g.input[0].name else None
        assert c, ('a two-row mean of the input only', n.name)
        w = np.zeros((PAIR_CO, c, 3, 3), np.float32)
        for ch in range(c):
            w[ch, ch, 1, 1] = w[ch, ch, 2, 1] = 0.5
        pair.append(nh.from_array(w, n.name + '_pair'))
        keep[k] = helper.make_node('Conv', [n.input[0], n.name + '_pair'], list(n.output), name=n.name,
                                   kernel_shape=[3, 3], strides=[2, 1], pads=[1, 1, 1, 1])
        users = [u for u in keep if n.output[0] in u.input]
        assert len(users) == 1 and users[0].op_type == 'Conv' and users[0].input[0] == n.output[0], \
            ('the two-row mean feeds one convolution', [u.op_type for u in users])
        wn = users[0].input[1]
        w1 = init[wn]
        assert w1.shape[1] == c, ('the layer after the mean takes its', c, 'channels', w1.shape)
        padded = np.zeros((w1.shape[0], PAIR_CO) + w1.shape[2:], np.float32)
        padded[:, :c] = w1
        pair.append(nh.from_array(padded, wn + '_wide'))
        users[0].input[1] = wn + '_wide'
used = {i for n in keep for i in n.input}
inits = [i for i in g.initializer if i.name in used] + [nh.from_array(eye, 'feat_eye')] + pair
graph = helper.make_graph(keep, 'lpr_rec_nt', list(g.input), outs, inits)
out = helper.make_model(graph, opset_imports=m.opset_import, ir_version=m.ir_version)
out, ok = onnxsim.simplify(out)
assert ok
onnx.save(out, dst)

# the same arithmetic: the streams joined, against the original
import onnxruntime as ort
H = int(g.input[0].type.tensor_type.shape.dim[2].dim_value)
x = np.random.default_rng(1).uniform(-1, 1, (1, 3, H, W)).astype(np.float32)
a = ort.InferenceSession(src).run(None, {g.input[0].name: x})
b = ort.InferenceSession(dst).run(None, {g.input[0].name: x})
names = [o.name for o in ort.InferenceSession(src).get_outputs()]
for j, name in enumerate(names):
    joined = np.concatenate([b[2 * k + j] for k in range(len(streams))], axis=3)
    err = np.abs(joined - a[j]).max() / (np.abs(a[j]).max() + 1e-12)
    print(name, len(streams), 'streams', joined.shape, 'max diff %.2e of its range' % err)
    assert joined.shape == a[j].shape and err < 1e-4, ('the streams are not the recognizer', name, err)
