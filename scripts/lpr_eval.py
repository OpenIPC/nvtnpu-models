# lpr_eval.py <out> [n]: the int8 plate pipeline against FP32 on the eval set
# (<out>/lpr/eval, lpr_cal.py); writes <out>/lpr_eval.md, non-zero on a
# failure.
#
# The int8 side is nvtc's simulator, bit-exact with the engine, through the
# steps the camera takes: the spotter on the window's Y, U, V (BT.601, 4:2:0,
# its chroma spread back to full size) less 128; the STN on the crop less 128,
# its head in float as majestic runs it; the recognizer on the crop the int8
# STN rectified, its two halves run apart and joined. The FP32 side is the
# same networks in float on the same inputs (the spotter without its colour
# conversion layer, on the same Y, U, V). The gate, as xmnpu-models', on
# synthetic plates the FP32 models were never trained on: the spotter finds
# the plate where it was pasted (IoU >= 0.5) on at least FIND of them in
# FP32, and int8 finds it on at least PASS of those; int8 reads the same text
# on at least READ of the ones FP32 reads right; and the recognizer's
# features keep a mean cosine similarity of at least COS.
import glob
import json
import os
import struct
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lpr  # noqa: E402
from compile import network  # noqa: E402
from nvtc import ir, quant, sim  # noqa: E402

FIND, PASS, READ, COS = 0.60, 0.92, 0.90, 0.98
CAMERA_PASS, READ_FP = 0.85, 0.25
CAMERA_SCORE = 0.40  # the score majestic reads a plate from
SPOT_SCORE = 0.10    # here any plate the spotter rates at all is compared

out = sys.argv[1]
ev, G = f'{out}/lpr/eval', lpr.tps_matrix()


def model(name, onnx_path):
    """(int8 run, float run) of a compiled model, on integer engine inputs"""
    scales = json.load(open(f'{out}/{name}.nvtm.scales.json'))
    mode = scales.get('#input', 'image')
    nodes, inp, shape, outs = network(onnx_path, mode)
    q = {n.out: quant.qconv(n, scales, outs) for n in nodes if n.kind == 'conv'}
    s_in = 1.0 / 255 if mode == 'image' else 1.0 / 128

    def q8(x):
        t = sim.run(nodes, q, inp, x)
        return [t[o] * scales[o] for o in outs]

    def fp(x):
        t = ir.run_float(nodes, inp, x * s_in)
        return [t[o] for o in outs]
    return q8, fp


def head(path):
    b = open(path, 'rb').read()
    assert b[:4] == b'LPRS'
    _, n_in, hidden, n_out = struct.unpack('<4I', b[4:20])
    a = np.frombuffer(b, '<f4', offset=20)
    parts, o = [], 0
    for s in [(hidden, n_in), (hidden,), (n_out, hidden), (n_out,)]:
        n = int(np.prod(s))
        parts.append(a[o:o + n].reshape(s))
        o += n
    W1, b1, W2, b2 = parts
    return lambda maps: W2 @ np.maximum(W1 @ maps.reshape(maps.shape[0], -1).mean(1) + b1, 0) + b2


def camera_yuv(rgb):
    """a window as the camera's NV12 gives it to the spotter: Y, U, V less 128"""
    y, uv = lpr.rgb_to_nv12(rgb)
    up = lambda p: p.repeat(2, 0).repeat(2, 1)  # noqa: E731
    return np.stack([y, up(uv[..., 0]), up(uv[..., 1])]).astype(np.int64) - 128


def box_iou(a, b):
    ax0, ay0 = a.min(0); ax1, ay1 = a.max(0)
    bx0, by0 = b.min(0); bx1, by1 = b.max(0)
    w, h = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - i)


spot_q, spot_fp = model('lpr_spotter', f'{out}/onnx/lpr_spotter.onnx')
stn_q, _ = model('lpr_stn', f'{out}/onnx/lpr_stn_conv.onnx')
rec_q, _ = model('lpr_rec', f'{out}/onnx/lpr_rec_nt.onnx')
stn_head = head(f'{out}/lpr_stn_head.bin')
stn = ort.InferenceSession(f'{out}/onnx/lpr_stn.onnx', providers=['CPUExecutionProvider'])
rec = ort.InferenceSession(f'{out}/onnx/lpr_rec.onnx', providers=['CPUExecutionProvider'])
norm = lambda u8: ((u8.astype(np.float32) - 128) / 128).transpose(2, 0, 1)[None]  # noqa: E731
signed = lambda u8: u8.transpose(2, 0, 1).astype(np.int64) - 128  # noqa: E731
dec = lpr.Decoder(f'{out}/lpr_dec.bin')
ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{ev}/stn/*.npy'))]
ids = ids[:int(sys.argv[2])] if len(sys.argv) > 2 else ids
truth = open(f'{ev}/plates.txt').read().split()
where = np.load(f'{ev}/quads.npy')
fp_found = both_found = same_text = fp_ok = q_ok = kept = cam_fp = cam_both = 0
cos = []
for k, i in enumerate(ids):
    x = camera_yuv(np.load(f'{ev}/spot/{i}.npy'))
    o_fp, o_q = spot_fp(x), spot_q(x)
    a, b = lpr.spot_best(*o_fp, SPOT_SCORE), lpr.spot_best(*o_q, SPOT_SCORE)
    hit = lambda d: d is not None and box_iou(d, where[k]) >= 0.5  # noqa: E731
    fp_found += hit(a)
    both_found += hit(a) and hit(b)
    ca, cb = lpr.spot_best(*o_fp, CAMERA_SCORE), lpr.spot_best(*o_q, CAMERA_SCORE)
    cam_fp += hit(ca)
    cam_both += hit(ca) and hit(cb)

    crop = np.load(f'{ev}/stn/{i}.npy')
    r = stn.run(None, {'image': norm(crop)})[0].reshape(-1)
    feat, proj = rec.run(None, {'image': norm(lpr.rectify(crop, G, r))})
    t_fp = dec(feat[0, :, 0, :].T, proj[0, :, 0, :].T)
    ctrl = stn_head(stn_q(signed(crop))[0]).astype(np.float32)
    rq = lpr.rectify(crop, G, ctrl).astype(np.uint8)
    h = [rec_q(signed(rq[j * 32:(j + 1) * 32])) for j in range(2)]
    fq = np.concatenate([h[0][0], h[1][0]], axis=2)[:, 0, :].T
    pq = np.concatenate([h[0][1], h[1][1]], axis=2)[:, 0, :].T
    t_q = dec(fq, pq)
    same_text += t_fp == t_q
    fp_ok += t_fp == truth[k]
    q_ok += t_q == truth[k]
    kept += t_fp == truth[k] and t_q == t_fp
    f, g = feat[0, :, 0, :].T.ravel(), fq.ravel()
    cos.append(float(f @ g / (np.linalg.norm(f) * np.linalg.norm(g) + 1e-12)))
n = len(ids)
rows = ['| check | FP32 against int8 (nvtc simulator, bit-exact with the engine) |', '|---|---|',
        f'| spotter: the pasted plate found, FP32 | {fp_found}/{n} |',
        f'| spotter: int8 finds it too | {both_found}/{fp_found} |',
        f"| spotter at the camera's {CAMERA_SCORE:.2f}: FP32, and int8 too | {cam_fp}/{n}, {cam_both}/{cam_fp} |",
        f'| recognizer: the same text where FP32 reads it right | {kept}/{fp_ok} |',
        f'| recognizer: features, mean cosine similarity | {np.mean(cos):.4f} |',
        f'| recognizer: the same text, all | {same_text}/{n} |',
        f'| synthetic plates read right, FP32 / int8 | {fp_ok}/{n} / {q_ok}/{n} |']
ok = (fp_found >= FIND * n and both_found >= PASS * fp_found
      and cam_both >= CAMERA_PASS * cam_fp and fp_ok >= READ_FP * n
      and kept >= READ * fp_ok and np.mean(cos) >= COS)
open(f'{out}/lpr_eval.md', 'w').write('\n'.join(rows) + '\n')
print('\n'.join(rows))
sys.exit(0 if ok else 1)
