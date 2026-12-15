# yunet_eval.py <model.onnx> <model.nvtm> <pictures dir> <out.md>
#
# The face detector (yunet_export.py) compiled to int8 against its FP32 ONNX,
# on held-out pictures: person crops (yunet_crops.py, .npy at the network's
# size) or whole pictures (.jpg, stretched to it as compile.py stretches
# them). The int8 side is nvtc's
# simulator, bit-exact with the engine (HARDWARE.md), the FP32 side
# onnxruntime on the same pixels, so this measures quantization alone. There
# are no face labels on these pictures: FP32's faces are the reference.
#
# The faces FP32 finds at or above PASS_SCORE need an int8 one overlapping
# them by PASS_IOU, scoring at least PASS_SCORE - MARGIN (a face both find at
# 0.61 and 0.59 is not lost), and the other way round; those that go
# without, either side's, may number at most MAX_UNMATCHED of FP32's faces,
# as eval.py counts, or this exits non-zero. Also reported: recall and
# precision at PASS_SCORE, the scores' and boxes' differences, and the
# landmarks' distance from FP32's, as a share of the face's width. Faces are
# matched one to one; fewer than MIN_FACES of FP32's fail the check too.
#
# decode() is the reference decode for the camera, of the .nvtm's twelve int16
# outputs (each element times its tensor's scale, FORMAT.md):
#
#   cls_s, obj_s   1 x H/s x W/s   logits: score = sqrt(sigmoid(cls) * sigmoid(obj))
#   bbox_s         4 x H/s x W/s   dx, dy, log w, log h of the cell at column c, row r:
#                                  centre ((c + dx) s, (r + dy) s), size (e^lw s, e^lh s)
#   kps_s         10 x H/s x W/s   right eye, left eye, nose tip, right and left
#                                  mouth corner, x and y each: ((c + kx) s, (r + ky) s)
#
# for s = 8, 16, 32, in input pixels; then NMS. It is OpenCV's FaceDetectorYN
# decode (modules/objdetect/src/face_detect.cpp), the sigmoids moved out of
# the network.
import json
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvtc import ir, quant, sim  # noqa: E402
from compile import calibration  # noqa: E402

PASS_SCORE, PASS_IOU, MARGIN, MAX_UNMATCHED = 0.6, 0.5, 0.1, 0.05
MIN_FACES = 10      # FP32 finds 70 and 33 on the release's pictures, 23 and 13 on CI's
STRIDES = (8, 16, 32)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def decode(o, conf=0.6, nms=0.3):
    """o: output name -> float C x h x w map. [(x1, y1, x2, y2, score, 10 landmark coordinates)],
    best first."""
    det = []
    for s in STRIDES:
        score = np.sqrt(np.clip(sigmoid(o[f'cls_{s}'][0]), 0, 1) * np.clip(sigmoid(o[f'obj_{s}'][0]), 0, 1))
        b, k = o[f'bbox_{s}'], o[f'kps_{s}']
        for r, c in zip(*np.nonzero(score >= conf)):
            cx, cy = (c + b[0, r, c]) * s, (r + b[1, r, c]) * s
            w, h = np.exp(b[2, r, c]) * s, np.exp(b[3, r, c]) * s
            kp = [(v + (c if i % 2 == 0 else r)) * s for i, v in enumerate(k[:, r, c])]
            det.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, float(score[r, c]), *kp))
    det.sort(key=lambda d: -d[4])
    kept = []
    for d in det:
        if all(overlap(e, d) <= nms for e in kept):
            kept.append(d)
    return kept


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def match(xs, ys):
    """One to one, the pairs overlapping most first: [(x, y)] with IoU >= PASS_IOU.
    A face can stand for one face of the other side only."""
    pairs = sorted(((overlap(x, y), i, j) for i, x in enumerate(xs) for j, y in enumerate(ys)), reverse=True)
    used_x, used_y, out = set(), set(), []
    for iou, i, j in pairs:
        if iou < PASS_IOU:
            break
        if i not in used_x and j not in used_y:
            used_x.add(i)
            used_y.add(j)
            out.append((xs[i], ys[j], iou))
    return out


def main(onnx_path, nvtm_path, pic_dir, out_md):
    nodes, inp, shape, outs = ir.load(onnx_path)
    scales = json.load(open(nvtm_path + '.scales.json'))
    q = {n.out: quant.qconv(n, scales, outs) for n in nodes if n.kind == 'conv'}
    sess = ort.InferenceSession(onnx_path)
    names = [o.name for o in sess.get_outputs()]
    pics = calibration(pic_dir, shape[2], shape[3])
    assert pics, pic_dir
    ref_n = int8_n = unmatched = tp = int8_tp = 0
    dscore, diou, dkps = [], [], []
    for x in pics:
        t = sim.run(nodes, q, inp, x.astype(np.int64))
        f = dict(zip(names, (o[0] for o in sess.run(None, {inp: (x.astype(np.float32) / 255)[None]}))))
        i = {o: t[o] * scales[o] for o in outs}
        df, di = decode(f, PASS_SCORE - MARGIN), decode(i, PASS_SCORE - MARGIN)
        sf = [d for d in df if d[4] >= PASS_SCORE]
        si = [d for d in di if d[4] >= PASS_SCORE]
        ref_n += len(sf)
        int8_n += len(si)
        # the gate: each side's faces at PASS_SCORE against the other's
        # down to PASS_SCORE - MARGIN
        for d, m, iou in match(sf, di):
            dscore.append(abs(m[4] - d[4]))
            diou.append(iou)
            dkps.append(np.hypot(*(np.subtract(m[5:], d[5:]).reshape(5, 2).T)).mean() / (d[2] - d[0]))
        unmatched += len(sf) - len(match(sf, di)) + len(si) - len(match(si, df))
        # recall and precision: both sides at PASS_SCORE
        both = len(match(sf, si))
        tp += both
        int8_tp += both
    ok = unmatched <= MAX_UNMATCHED * max(ref_n, 1) and ref_n >= MIN_FACES
    if ref_n < MIN_FACES:
        print(f'{nvtm_path}: FP32 finds {ref_n} faces, fewer than {MIN_FACES}: nothing to compare')
    rec, prec = tp / max(ref_n, 1), int8_tp / max(int8_n, 1)
    row = (f'| {os.path.basename(nvtm_path)} | {len(pics)} | {ref_n} | {int8_n} | {rec:.3f} | {prec:.3f} | '
           f'{unmatched} of {ref_n} | {np.mean(diou) if diou else 0:.3f} | '
           f'{np.max(dscore) if dscore else 0:.3f} | {np.mean(dkps) if dkps else 0:.3f} | {"pass" if ok else "FAIL"} |\n')
    with open(out_md, 'a') as fo:
        fo.write(row)
    print(row, end='')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main(*sys.argv[1:5])
