# sface_eval.py <model.onnx> <model.nvtm> <out.md> <faces dir> <portraits dir> <pairs.csv | -> [original.onnx]
#
# The face recognizer (sface_export.py) compiled to int8 against its FP32
# ONNX, on held-out aligned faces (sface_crops.py, .npy): <faces dir>, the
# COCO pictures' faces, and <portraits dir>, one face a portrait named by
# its picture. The int8 side is nvtc's simulator (bit-exact with the
# engine, HARDWARE.md), the FP32 side onnxruntime on the same pixels.
#
#   cosine       between each face's int8 and FP32 embeddings: mean, least
#   pairs        <pairs.csv> (file_x, file_y, Decision Yes/No: the same
#                person or not), those whose two portraits are both in
#                <portraits dir>: the cosine of the two embeddings, the
#                same person's least and median, different persons' median
#                and most, and the share of pairs THRESHOLD tells apart
#                right, FP32 / int8; with - for <pairs.csv> (deepface's
#                portraits not fetched, sface.sh), no pairs: the cells say -
#
# With [original.onnx], opencv_zoo's SFace as published, also FP32's mean
# cosine against it: what the export itself changes (the slopes above 1,
# the padding at pixel 128).
#
# Fails (exits non-zero) on a mean cosine below MIN_MEAN or any below
# MIN_ONE, fewer than MIN_FACES faces, or, given the pairs, none of either
# kind or int8 telling them apart worse than FP32 by more than MAX_PAIR_LOSS.
#
# The embedding is the .nvtm's one output, `embedding`, 128 int16 values,
# each times the tensor's scale; it is compared by cosine, so neither the
# scale nor the length matters: the recorder divides it by its length (L2)
# and takes dot products.
import csv
import glob
import json
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nvtc import quant, sim  # noqa: E402
from compile import network  # noqa: E402

MIN_MEAN, MIN_ONE, MIN_FACES, MAX_PAIR_LOSS = 0.98, 0.95, 20, 0.02
THRESHOLD = 0.363       # OpenCV's for SFace's cosine (opencv_zoo's demo)


def cos(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def load(onnx_path, nvtm_path):
    scales = json.load(open(nvtm_path + '.scales.json'))
    nodes, inp, shape, outs = network(onnx_path, scales.get('#input', 'image'), scales.get('#dw_chunk'))
    q = {n.out: quant.qconv(n, scales, outs) for n in nodes if n.kind == 'conv'}
    return (nodes, q, inp, outs), scales


def embed_int8(model, x):
    """x: planar R, G, B uint8 112 x 112 -> the int16 embedding (128), as the engine writes it."""
    nodes, q, inp, outs = model
    return sim.run(nodes, q, inp, x.astype(np.int64) - 128)[outs[0]].ravel()


def faces(d):
    return {os.path.basename(p)[:-4]: np.load(p).transpose(2, 0, 1) for p in sorted(glob.glob(os.path.join(d, '*.npy')))}


def pairs(rows, e):
    """(same-person cosines, different-person cosines) of the pairs both of whose faces e has."""
    same, diff = [], []
    for r in rows:
        a, b = r['file_x'][:-4], r['file_y'][:-4]
        if a in e and b in e:
            (same if r['Decision'] == 'Yes' else diff).append(cos(e[a], e[b]))
    return np.array(same), np.array(diff)


def right(same, diff):
    return ((same >= THRESHOLD).sum() + (diff < THRESHOLD).sum()) / max(len(same) + len(diff), 1)


def main(onnx_path, nvtm_path, out_md, face_dir, portrait_dir, pairs_csv, original=None):
    model, scales = load(onnx_path, nvtm_path)
    sess = ort.InferenceSession(onnx_path)
    orig = ort.InferenceSession(original) if original else None
    coco, portraits = faces(face_dir), faces(portrait_dir)
    cs, co, ef, ei = [], [], {}, {}
    for name, x in list(coco.items()) + [('#' + k, v) for k, v in portraits.items()]:
        f = sess.run(None, {'image': ((x.astype(np.float32) - 128) / 128)[None]})[0].ravel()
        i = embed_int8(model, x)
        cs.append(cos(i, f))
        if orig:
            co.append(cos(orig.run(None, {'data': x.astype(np.float32)[None]})[0], f))
        if name.startswith('#'):
            ef[name[1:]], ei[name[1:]] = f, i
    cs = np.array(cs)
    head = (f'| {os.path.basename(nvtm_path)} | {len(coco)} + {len(portraits)} | {cs.mean():.4f} | {cs.min():.4f} | ')
    tail = f'{np.mean(co) if co else float("nan"):.4f} | '
    ok = len(cs) >= MIN_FACES and cs.mean() >= MIN_MEAN and cs.min() >= MIN_ONE
    if pairs_csv != '-':
        rows = list(csv.DictReader(open(pairs_csv)))
        sf, df = pairs(rows, ef)
        si, di = pairs(rows, ei)
        ok = ok and len(si) > 0 and len(di) > 0 and right(si, di) >= right(sf, df) - MAX_PAIR_LOSS
    if pairs_csv == '-' or not (len(si) and len(di)):
        row = head + ('- | - | - | - | ' if pairs_csv == '-' else f'{len(si)} + {len(di)} | - | - | - | ') + tail
    else:
        row = (head + f'{len(si)} + {len(di)} | {si.min():.3f} / {np.median(si):.3f} | '
               f'{np.median(di):.3f} / {di.max():.3f} | {right(sf, df):.3f} / {right(si, di):.3f} | ' + tail)
    row += f'{"pass" if ok else "FAIL"} |\n'
    with open(out_md, 'a') as fo:
        fo.write(row)
    print(row, end='')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main(*sys.argv[1:8])
