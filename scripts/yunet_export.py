# yunet_export.py <face_detection_yunet_2023mar.onnx> <H> <W> <out.onnx>
#
# OpenCV's YuNet face detector (opencv_zoo, MIT), made into what the engine
# runs: the network at H x W (each a multiple of 32: three maxpools and the
# first stride-2 layer make stride 32, and the neck adds stride 32's map,
# upsampled, to stride 16's), its outputs the twelve raw head maps
#
#   cls_8 cls_16 cls_32  obj_8 obj_16 obj_32  bbox_8 bbox_16 bbox_32  kps_8 kps_16 kps_32
#
# each 1 x C x H/s x W/s (C 1, 1, 4, 10) before the original's Transpose,
# Reshape and, for cls and obj, Sigmoid, which are the camera's (the decode
# in yunet_eval.py, as eval.py's for YOLOv8). YuNet takes B, G, R pixels as
# 0..255; the first convolution's input channels are reversed and its weights
# scaled by 255, so the network takes the engine's image input, planar R, G, B
# as 0..1, and computes the same.
import sys

import numpy as np
import onnx
import onnxsim
from onnx import helper, numpy_helper as nh

NAMES = [f'{k}_{s}' for k in ('cls', 'obj', 'bbox', 'kps') for s in (8, 16, 32)]

src, H, W, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
assert H % 32 == 0 and W % 32 == 0, ('YuNet wants each side a multiple of 32', H, W)
m = onnx.load(src)
g = m.graph
init = {t.name: t for t in g.initializer}
prod = {o: n for n in g.node for o in n.output}

# each output back to the convolution its Transpose reads
heads = {}
for o in NAMES:
    n = prod[o]
    while n.op_type != 'Conv':
        assert n.op_type in ('Sigmoid', 'Reshape', 'Transpose'), (o, n.op_type)
        n = prod[n.input[0]]
    heads[o] = n.output[0]
tail = set()
for o in NAMES:
    n = prod[o]
    while n.op_type != 'Conv':
        tail.add(n.name or id(n))
        n = prod[n.input[0]]
keep = [n for n in g.node if (n.name or id(n)) not in tail]
for n in keep:
    n.output[:] = [next((k for k, v in heads.items() if v == o), o) for o in n.output]
    n.input[:] = [next((k for k, v in heads.items() if v == i), i) for i in n.input]
del g.node[:]
g.node.extend(keep)

# B, G, R as 0..255 -> R, G, B as 0..1
first = next(n for n in g.node if n.input[0] == g.input[0].name)
assert first.op_type == 'Conv'
w = nh.to_array(init[first.input[1]]).astype(np.float32)
assert w.shape[1] == 3
init[first.input[1]].CopyFrom(nh.from_array(np.ascontiguousarray(w[:, ::-1] * 255), first.input[1]))

dims = g.input[0].type.tensor_type.shape.dim
dims[2].dim_value, dims[3].dim_value = H, W
del g.output[:]
CH = {'cls': 1, 'obj': 1, 'bbox': 4, 'kps': 10}
for o in NAMES:
    k, s = o.split('_')
    g.output.append(helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, [1, CH[k], H // int(s), W // int(s)]))
del g.value_info[:]
m, ok = onnxsim.simplify(m)
assert ok
onnx.checker.check_model(m)
onnx.save(m, dst)
print(dst, H, W, [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
