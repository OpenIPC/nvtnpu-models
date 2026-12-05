# stn_head.py <lpr_stn.onnx> <out.onnx> <lpr_stn_head.bin>: the plate STN
# split in two, as OpenIPC/xmnpu-models' stn_xm.py splits it for its NPU.
#
# Its three convolutions go to the engine (<out.onnx>, compiled to
# lpr_stn.nvtm): the output is their last ReLU, 32 maps. The rest -- the
# average over those maps and the two fully connected layers that make the 40
# control-point outputs -- is majestic's, in float, from <lpr_stn_head.bin>:
#
#   "LPRS", u32 version 1, u32 in, hidden, out, then float32 little-endian
#   W1[hidden][in], b1[hidden], W2[out][hidden], b2[out]
#
# Quantized, those two small layers were where the STN lost its precision on
# the XMedia NPU (the grid off by 0.55 px at the median against FP32; in
# float, 0.09). The NT9856x's engine has no dense layer at all.
import struct
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, utils

src, dst, head = sys.argv[1:4]
m = onnx.load(src)
g = m.graph
w = {i.name: nh.to_array(i) for i in g.initializer}
gap = next(n for n in g.node if n.op_type == "GlobalAveragePool")
gemm = [n for n in g.node if n.op_type == "Gemm"]
relu = [n for n in g.node if n.op_type == "Relu" and n.input[0] == gemm[0].output[0]]
assert len(gemm) == 2 and len(relu) == 1 and gemm[1].output[0] == "ctrl_raw"
for n in gemm:
    a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
    assert a.get("transB", 0) == 1 and a.get("alpha", 1.0) == 1.0 and a.get("beta", 1.0) == 1.0, a

convs = utils.Extractor(m).extract_model(["image"], [gap.input[0]])
onnx.save(convs, dst)

W1, b1 = w[gemm[0].input[1]], w[gemm[0].input[2]]
W2, b2 = w[gemm[1].input[1]], w[gemm[1].input[2]]
hidden, n_in = W1.shape
n_out = W2.shape[0]
with open(head, "wb") as f:
    f.write(b"LPRS" + struct.pack("<4I", 1, n_in, hidden, n_out))
    for a in (W1, b1, W2, b2):
        f.write(np.ascontiguousarray(a, "<f4").tobytes())

# Check: the two halves together are the STN.
import onnxruntime as ort  # noqa: E402

x = np.random.RandomState(0).uniform(-1, 1, (1, 3, 70, 130)).astype(np.float32)
whole = ort.InferenceSession(src).run(None, {"image": x})[0].reshape(-1)
maps = ort.InferenceSession(dst).run(None, {"image": x})[0]
h = np.maximum(W1 @ maps.reshape(maps.shape[1], -1).mean(1) + b1, 0)
err = float(np.abs(W2 @ h + b2 - whole).max())
print(f"lpr_stn: {maps.shape[1]} maps of {maps.shape[2]}x{maps.shape[3]} on the engine, "
      f"head {n_in}-{hidden}-{n_out} on the CPU; against the whole, max difference {err:.2e}")
assert err < 1e-4
