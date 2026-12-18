# compile.py <model.onnx> <calibration dir> <out.nvtm> [image|signed|yuv] [dw-chunk]
#
# Compiles an ONNX network for the NT9856x CNN engine: calibrates every
# tensor on the calibration set, quantizes (int8 activations, 12-bit
# per-channel weights), lowers to striped engine layers and writes the .nvtm
# (FORMAT.md). Also writes <out>.scales.json, the calibration it used and the
# input mode, so a recompile and the evals simulate exactly what was compiled.
#
# The calibration set is .jpg pictures (stretched to the network's input) or
# .npy arrays already at its size (H x W x 3, uint8). The input mode is how
# the camera hands the network its picture:
#   image   uint8 pixels in the engine's image mode, the network's 0..1
#   signed  int8 pixel - 128, the network's (pixel - 128) / 128; the
#           engine's zero padding is then the network's zero, as trained
#   yuv     the network's leading RGB -> BT.601 (YUV - 128) / 128 layer
#           dropped (ir.drop_input_yuv): int8 Y, U, V - 128, straight from
#           the camera's NV12
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from nvtc import emit, ir, ll, nvtm, quant  # noqa: E402

MODES = ('image', 'signed', 'yuv')


def load_image(path, H, W):
    """A camera frame stretched to W x H, planar RGB uint8."""
    return cv2.resize(cv2.imread(path), (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].transpose(2, 0, 1).copy()


def network(onnx_path, mode, dw_chunk=None):
    nodes, inp, shape, outs = ir.load(onnx_path, dw_chunk)
    if mode == 'yuv':
        ir.drop_input_yuv(nodes, inp)
    return nodes, inp, shape, outs


def as_input(rgb, mode):
    """A planar RGB uint8 picture as the engine is given it (integers)."""
    if mode == 'image':
        return rgb.astype(np.int64)
    if mode == 'signed':
        return rgb.astype(np.int64) - 128
    return camera_yuv(rgb)


def camera_yuv(rgb):
    """A planar RGB picture as the camera hands it over in yuv mode: its NV12
    (BT.601 full range, chroma averaged over 2x2), chroma spread back over each
    block, every plane less 128. Calibration and lpr_eval both go through this."""
    from lpr import rgb_to_nv12
    y, uv = rgb_to_nv12(rgb.transpose(1, 2, 0))
    up = lambda p: p.repeat(2, 0).repeat(2, 1)  # noqa: E731
    return np.stack([y, up(uv[..., 0]), up(uv[..., 1])]).astype(np.int64) - 128


def in_scale(mode):
    return 1.0 / 255 if mode == 'image' else 1.0 / 128


def compile_model(onnx_path, scales):
    mode = scales.get('#input', 'image')
    nodes, inp, shape, outs = network(onnx_path, mode, scales.get('#dw_chunk'))
    q = {n.out: quant.qconv(n, scales, outs) for n in nodes if n.kind == 'conv'}
    A, loc, shp, layers, counts = emit.emit(nodes, q, inp, shape, outs, image_input=mode == 'image')
    prog_off = A.alloc(len(layers) * (len(ll.REGS) + 1) * 8)
    prog, relocs = ll.chain(layers, prog_off)
    for t in [inp] + outs:
        _, C, H, W, b, row, ch = loc[t]
        assert row == W * b and ch == H * row, ('the .nvtm holds packed C x H x W tensors only', t)
    flags = nvtm.T_INPUT | {'image': nvtm.T_IMAGE, 'signed': nvtm.T_SIGNED, 'yuv': nvtm.T_SIGNED | nvtm.T_YUV}[mode]
    tensors = [(inp, *loc[inp][:5], flags, in_scale(mode))]
    for o in outs:
        tensors.append((o, *loc[o][:5], nvtm.T_SIGNED, scales[o]))
    return A, prog_off, prog, relocs, tensors, counts, (nodes, inp, shape, outs, q, loc)


def calibration(cal_dir, H, W):
    """planar RGB uint8 pictures"""
    npys = sorted(glob.glob(os.path.join(cal_dir, '*.npy')))
    if npys:
        return [np.load(p).transpose(2, 0, 1) for p in npys]
    imgs = sorted(glob.glob(os.path.join(cal_dir, '*.jpg')))
    return [load_image(p, H, W) for p in imgs]


def main(onnx_path, cal_dir, out, mode='image', dw_chunk=None):
    assert mode in MODES, mode
    dw_chunk = [int(v) for v in dw_chunk.split(',')] if dw_chunk else None
    nodes, inp, shape, outs = network(onnx_path, mode, dw_chunk)
    pics = calibration(cal_dir, shape[2], shape[3])
    assert pics, 'no calibration pictures'
    amax = quant.calibrate(nodes, inp, [as_input(p, mode) * in_scale(mode) for p in pics])
    scales = quant.scales(nodes, inp, outs, amax, in_scale(mode))
    if mode != 'image':
        scales['#input'] = mode
    if dw_chunk:
        scales['#dw_chunk'] = dw_chunk
    A, prog_off, prog, relocs, tensors, counts, _ = compile_model(onnx_path, scales)
    nvtm.write(out, A.size, prog_off, prog, A.blobs, relocs, tensors)
    json.dump(scales, open(out + '.scales.json', 'w'), indent=0, sort_keys=True)
    print(f'{out}: {len(counts)} layers in {sum(counts)} stripes, arena {A.size} bytes, '
          f'program {len(prog)} bytes, {len(relocs)} relocations, {os.path.getsize(out)} bytes on disk')


if __name__ == '__main__':
    main(*sys.argv[1:6])
