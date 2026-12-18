#!/bin/bash
# sface.sh <out> <cache>: the face recognizer, sface-112.nvtm: OpenCV's SFace
# (face_recognition_sface_2021dec.onnx in sources.txt, Apache-2.0), a
# 128-d embedding of a 112x112 face aligned by its five YuNet landmarks;
# called by build.sh.
#
# Calibrated on every third of deepface's labelled test portraits (by
# number: img3, img6, ...), and checked
# against FP32 on the faces of the COCO128 eval pictures and the other
# portraits, with deepface's pairs of those (sface_eval.py, into
# sface_eval.md, which fails the build). The portraits are optional in
# sources.txt: without all of them it is calibrated on the COCO128
# calibration pictures' faces and checked on the COCO faces only, no pairs.
# Either way the pictures stay in the build directory: the .nvtm holds the
# scales they gave, no picture.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "$1") cache=$(readlink -f "$2")
yunet=$cache/face_detection_yunet_2023mar.onnx dir=$out/faces/sface
# a depthwise convolution (3x3, 1x1) dearer than 58M (30M) multiply-adds as
# the engine's dense one is cut by channels (compile.py), the program kept
# within 255 blocks (ll.py)
chunk=8,58000000,30000000
rm -rf "${dir:?}"
mkdir -p "$dir/cal" "$dir/portraits"
# the portraits, only if every one sources.txt names is there (fetch.sh
# leaves out what it could not get): a partial set would calibrate on
# whatever happened to download
portraits=1
for f in $(sed -n 's/^?\(deepface\/[^ ]*\) .*/\1/p' "$src/sources.txt"); do
	[ -f "$cache/$f" ] || { portraits=0; break; }
done
if [ $portraits = 1 ]; then
	cal=() held=()
	for p in "$cache"/deepface/img*.jpg; do
		n=$(basename "$p" .jpg)
		if [ $((${n#img} % 3)) -eq 0 ]; then cal+=("$p"); else held+=("$p"); fi
	done
	python3 "$src/scripts/sface_crops.py" "$yunet" "$dir/cal" largest "${cal[@]}"
	python3 "$src/scripts/sface_crops.py" "$yunet" "$dir/portraits" largest "${held[@]}"
	pairs=$cache/deepface/master.csv
else
	echo "sface.sh: deepface's portraits not all fetched: calibrating on the COCO128 faces, no pairs checked" >&2
	python3 "$src/scripts/sface_crops.py" "$yunet" "$dir/cal" all "$out"/images/cal/*.jpg
	pairs=-
fi
python3 "$src/scripts/sface_crops.py" "$yunet" "$dir/eval" all "$out"/images/eval/*.jpg
python3 "$src/scripts/sface_export.py" "$cache/face_recognition_sface_2021dec.onnx" "$dir/cal" "$out/onnx/sface-112.onnx"
python3 "$src/scripts/compile.py" "$out/onnx/sface-112.onnx" "$dir/cal" "$out/sface-112.nvtm" signed "$chunk"
{
	echo "| model | faces, COCO + portraits | cosine int8 to FP32, mean | least | pairs, same + different | same person: least / median | different: median / most | told apart at 0.363, FP32 / int8 | FP32 to the original | |"
	echo "|---|---|---|---|---|---|---|---|---|---|"
} > "$out/sface_eval.md"
python3 "$src/scripts/sface_eval.py" "$out/onnx/sface-112.onnx" "$out/sface-112.nvtm" "$out/sface_eval.md" \
	"$dir/eval" "$dir/portraits" "$pairs" "$cache/face_recognition_sface_2021dec.onnx"
