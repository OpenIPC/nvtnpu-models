# compile.py <model.onnx> <calibration image dir> <out.nvtm>
#
# Compiles a head-less YOLOv8 ONNX (scripts/export.py) for the NT9856x CNN
# engine: calibrates every tensor on the images, quantizes (int8 activations,
# 12-bit per-channel weights), lowers to striped engine layers and writes the
# .nvtm (FORMAT.md). Also writes <out>.scales.json, the calibration it used, so
# eval.py simulates exactly what was compiled.
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from nvtc import emit, ir, ll, nvtm, quant  # noqa: E402


def load_image(path, H, W):
    """A camera frame as the model takes it: stretched to W x H, planar RGB."""
    return cv2.resize(cv2.imread(path), (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].transpose(2, 0, 1).copy()


def compile_model(onnx_path, scales):
    nodes, inp, shape, outs = ir.load(onnx_path)
    q = {n.out: quant.qconv(n, scales, outs) for n in nodes if n.kind == 'conv'}
    A, loc, shp, layers, counts = emit.emit(nodes, q, inp, shape, outs)
    prog_off = A.alloc(len(layers) * (len(ll.REGS) + 1) * 8)
    prog, relocs = ll.chain(layers, prog_off)
    tensors = [(inp, *loc[inp][:5], nvtm.T_INPUT | nvtm.T_IMAGE, 1.0 / 255)]
    for o in outs:
        tensors.append((o, *loc[o][:5], nvtm.T_SIGNED, scales[o]))
    return A, prog_off, prog, relocs, tensors, counts, (nodes, inp, shape, outs, q, loc)


def main(onnx_path, cal_dir, out):
    nodes, inp, shape, outs = ir.load(onnx_path)
    H, W = shape[2], shape[3]
    imgs = sorted(glob.glob(os.path.join(cal_dir, '*.jpg')))
    assert imgs, 'no calibration images'
    amax = quant.calibrate(nodes, inp, [load_image(p, H, W).astype(np.float64) / 255 for p in imgs])
    scales = quant.scales(nodes, inp, outs, amax)
    A, prog_off, prog, relocs, tensors, counts, _ = compile_model(onnx_path, scales)
    nvtm.write(out, A.size, prog_off, prog, A.blobs, relocs, tensors)
    json.dump(scales, open(out + '.scales.json', 'w'), indent=0, sort_keys=True)
    print(f'{out}: {len(counts)} layers in {sum(counts)} stripes, arena {A.size} bytes, '
          f'program {len(prog)} bytes, {len(relocs)} relocations, {os.path.getsize(out)} bytes on disk')


if __name__ == '__main__':
    main(*sys.argv[1:4])
