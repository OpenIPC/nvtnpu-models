# sface_export.py <face_recognition_sface_2021dec.onnx> <calibration faces dir> <out.onnx>
#
# OpenCV's SFace face recognizer (opencv_zoo's face_recognition_sface,
# Apache-2.0: a MobileNet of 3x3 depthwise and 1x1 convolutions, each with a
# BatchNorm and a PReLU, then a BatchNorm, a 50176 x 128 fully connected
# layer and another BatchNorm), made into what the engine runs. Its input is
# a 112x112 face aligned to the ArcFace five-point template (sface_crops.py),
# R, G, B as (pixel - 127.5) / 128; its output a 128-d embedding, compared by
# cosine.
#
# - Every BatchNorm goes into the convolution before it.
# - The input is the engine's signed one, R, G, B as (pixel - 128) / 128: the
#   half step is in the first layer's bias, and the engine's zero padding is
#   pixel 128 where SFace's is 127.5.
# - The engine has one activation slope a layer, PReLU one a channel. Each
#   PReLU becomes a layer of its own, exactly:
#       PReLU(z) = z + (1 - a) relu(-z)
#   a 1x1 depthwise convolution with weights -(1 - a), a ReLU and the add of
#   z: the residual form (x + act(conv(x))) the engine runs in one pass. A
#   slope above 1 (three channels of the first two layers, at most 1.12) is
#   taken as 1 (sface_eval.py reports what the export changes against the
#   original).
# - The final BatchNorm, Flatten, Gemm and BatchNorm are one 7x7 convolution
#   over the last 1024 x 7 x 7 map, 128 outputs: `embedding`, 1 x 128 x 1 x 1,
#   the only output. The recorder divides it by its length (L2) itself.
# - Channels are equalized for int8: the engine quantizes a tensor with one
#   scale, and SFace's channels differ in range by a hundred times, so the
#   small ones would keep a bit or two. Between one dense convolution (or
#   the first) and the next, a channel goes through a PReLU, a depthwise
#   convolution and a PReLU, each of which commutes with a positive scale
#   of that channel; so each channel is scaled up there (the producer's
#   weights and bias, the depthwise bias) and down in the consumer's input
#   weights, which computes the same in FP32 and uses more of int8's range.
#   The scale is the most that leaves every one of the four tensors' range
#   as it was on the calibration faces, at most MAX_GAIN, rounded down to a
#   quarter octave.
import glob
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper as nh

MAX_GAIN = 16.0


def fold(src):
    """[layer] of the original: dict(name, W, b, group, pads, strides, slope (PReLU or None))."""
    g = onnx.load(src).graph
    init = {t.name: nh.to_array(t).astype(np.float64) for t in g.initializer}
    attr = lambda n: {a.name: helper.get_attribute_value(a) for a in n.attribute}  # noqa: E731

    def bn(n):
        gam, bet, mu, var = (init[i] for i in n.input[1:5])
        s = gam / np.sqrt(var + attr(n).get('epsilon', 1e-5))
        return s, bet - mu * s

    order, layers, i = list(g.node), [], 0
    while i < len(order):
        n = order[i]
        if n.op_type in ('Sub', 'Mul', 'Dropout', 'Flatten'):
            i += 1
        elif n.op_type == 'Conv':
            a = attr(n)
            nb = order[i + 1]
            assert nb.op_type == 'BatchNormalization' and nb.input[0] == n.output[0], nb.op_type
            s, t = bn(nb)
            W = init[n.input[1]]
            b = init[n.input[2]] if len(n.input) > 2 else np.zeros(W.shape[0])
            layers.append(dict(name=n.output[0], W=W * s[:, None, None, None], b=b * s + t, group=a.get('group', 1),
                               pads=a['pads'], strides=a['strides'], slope=None))
            i += 2
        elif n.op_type == 'PRelu':
            layers[-1]['slope'] = init[n.input[1]].ravel()
            layers[-1]['prelu'] = n.output[0]
            i += 1
        elif n.op_type == 'BatchNormalization':
            # bn1, Flatten, Gemm, fc1's BatchNorm: one 7x7 convolution
            s1, t1 = bn(n)
            gemm = next(o for o in order[i:] if o.op_type == 'Gemm')
            bn2 = order[-1]
            assert bn2.op_type == 'BatchNormalization' and bn2.input[0] == gemm.output[0]
            ga = attr(gemm)
            assert ga.get('transB') == 1 and ga.get('alpha', 1) == 1 and ga.get('beta', 1) == 1
            Wf = init[gemm.input[1]].reshape(128, -1, 7, 7)
            bf = init[gemm.input[2]] + (Wf * t1[None, :, None, None]).sum((1, 2, 3))
            Wf = Wf * s1[None, :, None, None]
            s2, t2 = bn(bn2)
            layers.append(dict(name='embedding', W=Wf * s2[:, None, None, None], b=bf * s2 + t2, group=1,
                               pads=[0, 0, 0, 0], strides=[1, 1], slope=None))
            break
        else:
            raise NotImplementedError(n.op_type)
    # (pixel - 127.5) / 128 = (pixel - 128) / 128 + 0.5 / 128
    layers[0]['b'] = layers[0]['b'] + layers[0]['W'].sum((1, 2, 3)) * 0.5 / 128
    return layers


def build(layers, taps=()):
    """The engine's ONNX; taps: tensors made outputs too (for the ranges)."""
    nodes, params, x = [], {}, 'image'

    def const(name, v):
        params[name] = v.astype(np.float32)
        return name

    for L in layers:
        name = L['name']
        nodes.append(helper.make_node('Conv', [x, const(name + '_w', L['W']), const(name + '_b', L['b'])], [name],
                                      name=name, group=L['group'], kernel_shape=list(L['W'].shape[2:]),
                                      pads=L['pads'], strides=L['strides']))
        x = name
        if L['slope'] is not None:
            C = L['slope'].size
            k = np.clip(1 - L['slope'], 0, None)          # a slope above 1 taken as 1
            p = L['prelu']
            nodes += [
                helper.make_node('Conv', [x, const(p + '_w', -k.reshape(C, 1, 1, 1)), const(p + '_b', np.zeros(C))],
                                 [p + '_neg'], name=p + '_neg', group=C, kernel_shape=[1, 1]),
                helper.make_node('Relu', [p + '_neg'], [p + '_relu'], name=p + '_relu'),
                helper.make_node('Add', [p + '_relu', x], [p], name=p),
            ]
            x = p
    outs = [helper.make_tensor_value_info('embedding', onnx.TensorProto.FLOAT, [1, 128, 1, 1])]
    outs += [helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, [1, None, None, None]) for t in taps]
    graph = helper.make_graph(nodes, 'sface',
                              [helper.make_tensor_value_info('image', onnx.TensorProto.FLOAT, [1, 3, 112, 112])],
                              outs, [nh.from_array(v, k) for k, v in params.items()])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def equalize(layers, faces):
    """Scale each channel between two dense convolutions (see the top)."""
    dense = [i for i, L in enumerate(layers) if L['group'] == 1]
    segs = []
    for a, b in zip(dense, dense[1:]):
        mid = layers[a + 1:b]
        assert all(L['group'] == L['W'].shape[0] and L['W'].shape[1] == 1 for L in mid)
        assert all(L['slope'] is not None for L in layers[a:b])
        segs.append((a, b, [t for L in layers[a:b] for t in (L['name'], L['prelu'])]))
    taps = [t for _, _, ts in segs for t in ts]
    sess = ort.InferenceSession(build(layers, taps).SerializeToString())
    peak = {}
    for f in faces:
        x = ((np.load(f).transpose(2, 0, 1).astype(np.float32) - 128) / 128)[None]
        for t, v in zip(taps, sess.run(taps, {'image': x})):
            m = np.abs(v[0]).reshape(v.shape[1], -1).max(1)
            peak[t] = np.maximum(peak.get(t, 0), m)
    for a, b, ts in segs:
        # the most each channel may grow with every tensor's range unchanged
        s = np.min([peak[t].max() / np.maximum(peak[t], 1e-12) for t in ts], 0)
        # in quarter octaves, down: the last bits of onnxruntime's sums differ
        # from CPU to CPU, which must not change a weight's rounding
        s = 2 ** (np.floor(4 * np.log2(np.clip(s, 1, MAX_GAIN))) / 4)
        layers[a]['W'] = layers[a]['W'] * s[:, None, None, None]
        layers[a]['b'] = layers[a]['b'] * s
        for L in layers[a + 1:b]:
            L['b'] = L['b'] * s
        layers[b]['W'] = layers[b]['W'] / s[None, :, None, None]


if __name__ == '__main__':
    src, cal, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    layers = fold(src)
    faces = sorted(glob.glob(os.path.join(cal, '*.npy')))
    assert faces, cal
    equalize(layers, faces)
    onnx.save(build(layers), dst)
    print(dst, len(layers), 'convolutions,', len(faces), 'calibration faces')
