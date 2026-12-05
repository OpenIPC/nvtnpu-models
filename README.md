# nvtnpu-models

Object detectors compiled for the CNN engine of Novatek's NT9856x (NA51089:
NT98562, NT98566) camera SoCs, for majestic's object detection on OpenIPC
firmware, with a compiler of this repository's own (`nvtc/`).

| model | input | classes | engine time | memory |
|---|---|---|---|---|
| `yolov8n.nvtm` | 640x384 planar RGB | person, bicycle, car, motorcycle, bus, truck, cat, dog | 15.3 ms | 7.8 MB |

The model is OpenIPC/xmnpu-models' LeakyReLU fine-tune of Ultralytics' COCO
YOLOv8n, cut to those eight classes (`models.txt`), exported without its
decode/NMS head: six int16 outputs, a 64-channel DFL box map and a class map
per stride (8, 16, 32). Decoding is the camera's job. The time is one run of
the whole network on an NT98566, measured; the memory is the arena the camera
allocates from its media pool, weights (4.6 MB) and activations together.
Activation buffers whose lifetimes do not meet share memory (`emit.place`).

Each model comes with `<name>.json` (`manifests.json`, `scripts/manifest.py`):
what each class channel is to the camera (human, vehicle, animal) and a
`model` block with the labels, input, revision and the sha256 of its files.

## Why a compiler of its own

Novatek's model compiler for this engine is not available, so nvtc takes the
ONNX straight to the engine's own linked-list programs, the form the engine
fetches by itself. What it relies on about the engine is in `HARDWARE.md`,
each item measured on a camera, and `nvtc/sim.py` computes what the engine
computes, bit for bit: on an NT98566 all 89 tensors of yolov8n equalled the
simulator's when each had a buffer of its own, and the six outputs of the
shared-buffer build that is released equal them too (`HARDWARE.md`).

    ir.py      ONNX -> layers the engine can run: Conv with its LeakyReLU and,
               in C2f bottlenecks, the residual Add fused in; MaxPool; Resize;
               Concat, which costs nothing (each input is written into its
               slice of one buffer)
    quant.py   calibration and quantization: int8 activations, per tensor (the
               members of a Concat share one scale); 12-bit weights per output
               channel; requantization through the engine's 24-bit per-channel
               scale
    sim.py     the integer network, as the engine computes it
    emit.py    buffers, stripes that fit the engine's per-pass limits, and one
               chained program for the whole network
    ll.py      the program's encoding; regs.py, the registers it writes
    nvtm.py    the .nvtm file (FORMAT.md)

## Build

    pip install --require-hashes -r requirements.lock
    bash scripts/build.sh out

downloads the pinned checkpoint and images (`sources.txt`), exports
(`scripts/export.py`, the same as xmnpu-models'), compiles
(`scripts/compile.py`, calibrated on the first 24 coco128 images), checks
int8 against FP32 on the other 104 (`scripts/eval.py`, into `out/eval.md`)
and writes each model's `.json`.
The int8 side is the simulator, so the check is what the camera computes. A
model fails it if int8 loses more than 0.015 mAP50-95 against FP32 on the
images' labels, or if more than 5% of the confident detections (score 0.5, at
IoU 0.6) of either side have no counterpart on the other (scoring at least
0.4 there: a box found on both sides at 0.51 and 0.49 is not a loss).

Measured on a local build of this commit (the release notes carry each
release's own):

| model | images | FP32 mAP50 / 50-95 | int8 mAP50 / 50-95 | unmatched at score 0.5, IoU 0.6 |
|---|---|---|---|---|
| yolov8n.nvtm | 104 | 0.595 / 0.437 | 0.593 / 0.435 | 2 of 110 |

The build is reproducible: the same commit gives the same `.nvtm` bytes
(checked on every pull request). Releases are made only by the `release`
workflow, run by hand.

## Running a model

`FORMAT.md`: load the arena, relocate, write the input, one ioctl to
`kdrv_ai.ko`. No other part of the vendor's AI stack is needed.

## Licence

AGPL-3.0 (`LICENSE`).
