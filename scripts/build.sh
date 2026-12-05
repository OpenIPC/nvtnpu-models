#!/bin/bash
# build.sh [out-dir]
#
# The whole build, the same here and in .github/workflows/release.yml:
#   1. download the pinned weights and images (sources.txt), check their hashes
#   2. export each model in models.txt to head-less ONNX (export.py)
#   3. compile it for the NT9856x CNN engine (compile.py): calibrated on the
#      first CAL_IMAGES coco128 images
#   4. check the int8 network against FP32 on the rest (eval.py), into eval.md
#   5. the licence-plate networks (lpr.sh), checked into lpr_eval.md
#   6. <name>.json beside each model (manifest.py), and SHA256SUMS
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "${1:-$src/out}")
cache=$src/.cache cal=${CAL_IMAGES:-24} n_eval=${EVAL_IMAGES:-0}
# Everything generated, fresh: images, models, scores. A reused directory must not
# feed one run's images or failures into the next, nor leave a model to be published.
rm -rf "${out:?}/onnx" "${out:?}/images" "${out:?}/lpr" "$out"/*.nvtm "$out"/*.nvtm.scales.json "$out"/*.json "$out"/*.bin \
	"$out/eval.md" "$out/lpr_eval.md" "$out/failed" "$out/SHA256SUMS"
mkdir -p "$cache" "$out/onnx" "$out/images/cal" "$out/images/eval"

bash "$src/scripts/fetch.sh" "$src/sources.txt" "$cache"
[ -d "$cache/coco128" ] || unzip -qo -d "$cache" "$cache/coco128.zip"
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
grep -v '^#' "$src/models.txt" | while read -r name weights h w keep coco; do
	[ -n "$name" ] || continue
	python3 "$src/scripts/export.py" "$cache/$weights" "$h" "$w" "$keep" "$out/onnx/$name.onnx"
	python3 "$src/scripts/compile.py" "$out/onnx/$name.onnx" "$out/images/cal" "$out/$name.nvtm"
	python3 "$src/scripts/eval.py" "$out/onnx/$name.onnx" "$out/$name.nvtm" "$out/images/eval" \
		"$cache/coco128/labels/train2017" "$out/eval.md" "$coco" || echo "$name" >> "$out/failed"
done
cat "$out/eval.md"
[ ! -s "$out/failed" ] || { echo "failed the int8 check: $(cat "$out/failed")"; exit 1; }
bash "$src/scripts/lpr.sh" "$out" "$cache"
python3 "$src/scripts/manifest.py" "$out"
# what a release carries: the models and their manifests, not the calibration beside them
cd "$out" && sha256sum ./*.nvtm ./*.bin $(ls ./*.json | grep -v '\.scales\.json$') | sed 's# \./# #' > SHA256SUMS && cat SHA256SUMS
