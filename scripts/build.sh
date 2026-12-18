#!/bin/bash
# build.sh [out-dir]
#
# The whole build, the same here and in .github/workflows/release.yml:
#   1. download the pinned weights and images (sources.txt), check their hashes
#   2. export each model in models.txt to head-less ONNX (export.py)
#   3. compile it for the NT9856x CNN engine (compile.py): calibrated on the
#      first CAL_IMAGES coco128 images
#   4. check the int8 network against FP32 on the rest (eval.py), into eval.md
#      (a YuNet face detector instead: exported by yunet_export.py,
#      calibrated on the persons of those images, or on the images whole,
#      and checked by yunet_eval.py on the rest, into face_eval.md)
#   5. the licence-plate networks (lpr.sh), checked into lpr_eval.md
#   6. the face recognizer (sface.sh), checked into sface_eval.md
#   7. <name>.json beside each model (manifest.py), the YuNet and SFace
#      licences, and SHA256SUMS
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "${1:-$src/out}")
cache=$src/.cache cal=${CAL_IMAGES:-24} n_eval=${EVAL_IMAGES:-0}
# Everything generated, fresh: images, models, scores. A reused directory must not
# feed one run's images or failures into the next, nor leave a model to be published.
rm -rf "${out:?}/onnx" "${out:?}/images" "${out:?}/lpr" "${out:?}/faces" "$out"/*.nvtm "$out"/*.nvtm.scales.json "$out"/*.json \
	"$out"/*.bin "$out"/*-LICENSE.txt "$out/eval.md" "$out/face_eval.md" "$out/lpr_eval.md" "$out/sface_eval.md" "$out/failed" "$out/SHA256SUMS"
mkdir -p "$cache" "$out/onnx" "$out/images/cal" "$out/images/eval"

bash "$src/scripts/fetch.sh" "$src/sources.txt" "$cache"
# extracted afresh from the hash-checked zip every time: the labels place the
# face detector's calibration crops, and a stale tree must not move them
rm -rf "${cache:?}/coco128" && unzip -q -d "$cache" "$cache/coco128.zip"
imgs=$(ls "$cache"/coco128/images/train2017/*.jpg | sort)
echo "$imgs" | head -n "$cal" | xargs -I{} cp {} "$out/images/cal/"
if [ "$n_eval" -gt 0 ]; then
	echo "$imgs" | tail -n +"$((cal + 1))" | head -n "$n_eval" | xargs -I{} cp {} "$out/images/eval/"
else
	echo "$imgs" | tail -n +"$((cal + 1))" | xargs -I{} cp {} "$out/images/eval/"
fi

{
	echo "| model | images | FP32 mAP50 / 50-95 | int8 mAP50 / 50-95 | unmatched at score 0.5, IoU 0.6 | |"
	echo "|---|---|---|---|---|---|"
} > "$out/eval.md"
{
	echo "| model | pictures | FP32 faces | int8 faces | recall | precision | unmatched | box IoU | score diff, max | landmarks, of the face's width | |"
	echo "|---|---|---|---|---|---|---|---|---|---|---|"
} > "$out/face_eval.md"
labels=$cache/coco128/labels/train2017
grep -v '^#' "$src/models.txt" | while read -r name weights h w keep coco; do
	[ -n "$name" ] || continue
	if [[ $weights == face_detection_yunet_* ]]; then
		# keep: the pictures it is calibrated and checked on, persons (the
		# top of each person's box, yunet_crops.py) or frames (whole)
		python3 "$src/scripts/yunet_export.py" "$cache/$weights" "$h" "$w" "$out/onnx/$name.onnx"
		pics=$out/images
		if [ "$keep" = persons ]; then
			pics=$out/faces/$name
			for set in cal eval; do
				python3 "$src/scripts/yunet_crops.py" "$out/images/$set" "$labels" "$pics/$set" "$h" "$w"
			done
		fi
		python3 "$src/scripts/compile.py" "$out/onnx/$name.onnx" "$pics/cal" "$out/$name.nvtm"
		python3 "$src/scripts/yunet_eval.py" "$out/onnx/$name.onnx" "$out/$name.nvtm" "$pics/eval" "$out/face_eval.md" ||
			echo "$name" >> "$out/failed"
		continue
	fi
	python3 "$src/scripts/export.py" "$cache/$weights" "$h" "$w" "$keep" "$out/onnx/$name.onnx"
	python3 "$src/scripts/compile.py" "$out/onnx/$name.onnx" "$out/images/cal" "$out/$name.nvtm"
	python3 "$src/scripts/eval.py" "$out/onnx/$name.onnx" "$out/$name.nvtm" "$out/images/eval" \
		"$cache/coco128/labels/train2017" "$out/eval.md" "$coco" || echo "$name" >> "$out/failed"
done
cat "$out/eval.md" "$out/face_eval.md"
[ ! -s "$out/failed" ] || { echo "failed the int8 check: $(cat "$out/failed")"; exit 1; }
bash "$src/scripts/lpr.sh" "$out" "$cache"
bash "$src/scripts/sface.sh" "$out" "$cache"
python3 "$src/scripts/manifest.py" "$out"
# the YuNet weights' MIT notice and SFace's Apache-2.0 licence go with the
# models compiled from them
cp "$src/licenses/yunet-LICENSE" "$out/yunet-LICENSE.txt"
cp "$src/licenses/sface-LICENSE" "$out/sface-LICENSE.txt"
# what a release carries: the models and their manifests, not the calibration beside them
cd "$out" && sha256sum ./*.nvtm ./*.bin $(ls ./*.json | grep -v '\.scales\.json$') ./yunet-LICENSE.txt ./sface-LICENSE.txt | sed 's# \./# #' > SHA256SUMS && cat SHA256SUMS
