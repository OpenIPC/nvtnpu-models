#!/bin/bash
# lpr.sh <out> <cache>: the licence-plate networks majestic reads plates with --
# lpr_spotter.nvtm, lpr_stn.nvtm with lpr_stn_head.bin, lpr_rec.nvtm -- and the
# decoder it runs on the CPU (lpr_dec.bin), from lpr-onnx in sources.txt, the
# same networks OpenIPC/xmnpu-models, svpnpu-models and sgsnpu-models compile
# for their NPUs; called by build.sh.
#
# Calibrated on synthetic plates pasted into COCO128 pictures (lpr_cal.py),
# not on photographs of real ones, and checked against FP32 on a second
# synthetic set (lpr_eval.py, lpr_eval.md, which fails the build). LPR_CAL and
# LPR_EVAL set how many plates each set has (300; CI checks fewer).
set -euo pipefail
# One BLAS thread: these are small matrices. Threaded over a many-core host,
# the evaluation took 70 s of CPU a plate; on one thread, under 1 s.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "$1") cache=$(readlink -f "$2")
n_cal=${LPR_CAL:-300} n_eval=${LPR_EVAL:-300}
mkdir -p "$out/onnx"
tar -xzf "$cache/lpr-onnx-v1.tar.gz" -C "$out/onnx"
mv -f "$out/onnx/lpr_dec.bin" "$out/lpr_dec.bin"
for m in lpr_spotter lpr_stn lpr_rec; do
	python3 -c "import onnx, onnxsim, sys; s, ok = onnxsim.simplify(onnx.load(sys.argv[1])); assert ok; onnx.save(s, sys.argv[1])" \
		"$out/onnx/$m.onnx"
done
# the STN's three convolutions for the engine, its pooled head for the CPU;
# the recognizer as one half, run on each by the camera
python3 "$src/scripts/stn_head.py" "$out/onnx/lpr_stn.onnx" "$out/onnx/lpr_stn_conv.onnx" "$out/lpr_stn_head.bin"
python3 "$src/scripts/rec_nt.py" "$out/onnx/lpr_rec.onnx" "$out/onnx/lpr_rec_nt.onnx"

unzip -qo -j -d "$cache" "$cache/dejavu-fonts-ttf-2.37.zip" \
	'dejavu-fonts-ttf-2.37/ttf/DejaVuSansCondensed-Bold.ttf'
font=$cache/DejaVuSansCondensed-Bold.ttf coco=$cache/coco128/images/train2017
rm -rf "${out:?}/lpr"
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/cal" "$n_cal" 1
python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/eval" "$n_eval" 2
# the recognizer takes a half: each 64-row crop is two calibration pictures
python3 - "$out/lpr/cal" <<'EOF'
import glob, os, sys
import numpy as np
d = sys.argv[1]
os.makedirs(f'{d}/rec_half', exist_ok=True)
for p in sorted(glob.glob(f'{d}/rec/*.npy')):
    a, b = np.load(p), os.path.basename(p)[:-4]
    for k in range(2):
        np.save(f'{d}/rec_half/{b}_{k}.npy', a[32 * k:32 * (k + 1)])
EOF

python3 "$src/scripts/compile.py" "$out/onnx/lpr_spotter.onnx" "$out/lpr/cal/spot" "$out/lpr_spotter.nvtm" yuv
python3 "$src/scripts/compile.py" "$out/onnx/lpr_stn_conv.onnx" "$out/lpr/cal/stn" "$out/lpr_stn.nvtm" signed
python3 "$src/scripts/compile.py" "$out/onnx/lpr_rec_nt.onnx" "$out/lpr/cal/rec_half" "$out/lpr_rec.nvtm" signed
python3 "$src/scripts/lpr_eval.py" "$out"
