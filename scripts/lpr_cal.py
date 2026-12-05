# lpr_cal.py <coco-dir> <font.ttf> <out> <set-dir> <n> <seed>
#
# Inputs for the three licence-plate models, made from synthetic plates
# (lpr.py) pasted into COCO pictures: <set-dir>/spot (416x256 RGB windows;
# compile.py and lpr_eval.py give the spotter their BT.601 Y, U, V, as the
# camera does), <set-dir>/stn (70x130 BT.601 YUV crops) and <set-dir>/rec
# (128x64, rectified by the FP32 STN), uint8 .npy, and <set-dir>/plates.txt.
# The same seed gives the same set. From OpenIPC/xmnpu-models.
import glob
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lpr  # noqa: E402

coco, font, out, dst, n, seed = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
stn = ort.InferenceSession(f"{out}/onnx/lpr_stn.onnx", providers=["CPUExecutionProvider"])
G = lpr.tps_matrix()
pics = sorted(glob.glob(f"{coco}/*.jpg"))
rng = np.random.default_rng(seed)
for d in ("spot", "stn", "rec"):
    os.makedirs(f"{dst}/{d}", exist_ok=True)
texts, quads = [], []
for k in range(n):
    bg = np.asarray(Image.open(pics[k % len(pics)]).convert("RGB"))
    img, quad, text = lpr.scene(rng, bg, font)
    texts.append(text)
    win, at = lpr.window(img, quad, rng)
    np.save(f"{dst}/spot/{k:05d}.npy", win)
    quads.append(at)
    y, uv = lpr.rgb_to_nv12(img)
    crop = lpr.crop601(y, uv, quad)
    np.save(f"{dst}/stn/{k:05d}.npy", crop)
    raw = stn.run(None, {"image": ((crop.astype(np.float32) - 128) / 128).transpose(2, 0, 1)[None]})[0]
    # rounded to 1/4096 first: onnxruntime's last bit differs between CPUs, and
    # rectify() truncates, so an unrounded grid could flip a calibration pixel
    np.save(f"{dst}/rec/{k:05d}.npy", lpr.rectify(crop, G, np.round(raw.reshape(-1) * 4096) / 4096))
open(f"{dst}/plates.txt", "w").write("\n".join(texts) + "\n")
np.save(f"{dst}/quads.npy", np.stack(quads))  # the plates in the spot windows
print(f"{n} synthetic plates in {dst}")
