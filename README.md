# nvtnpu-models

Networks compiled for the CNN engine of Novatek's NT9856x (NA51089: NT98562,
NT98566) camera SoCs, for majestic's object detection and licence-plate
reading on OpenIPC firmware, with a compiler of this repository's own
(`nvtc/`).

| model | input | what | engine time | memory |
|---|---|---|---|---|
| `yolov8n.nvtm` | 640x384 planar RGB | person, bicycle, car, motorcycle, bus, truck, cat, dog | 15.3 ms | 7.8 MB |
| `lpr-spotter-v13b.nvtm` | 416x256 Y, U, V | licence plates, as oriented boxes | 6.3 ms | 2.9 MB |
| `lpr-world-v2-stn.nvtm` + `lpr-world-v2-stn_head.bin` | 130x70 Y, U, V | where on a plate's crop its characters are | 0.14 ms | 0.1 MB |
| `lpr-world-v2-rec.nvtm` + `lpr-world-v2-dec.bin` | 128x64 Y, U, V | the plate's text, and with `lpr-world-v2-region.bin` its country | about 18 ms | 9.7 MB |

Measured on an NT98566 (majestic, stored looks): the three plate networks
take 25.0 ms of engine a look together, against 19.5 ms with v1's half
recognizer run twice; the spotter's and the STN's times are v1's, their
shapes unchanged, so the whole recognizer is the rest.

The model is OpenIPC/xmnpu-models' LeakyReLU fine-tune of Ultralytics' COCO
YOLOv8n, cut to those eight classes (`models.txt`), exported without its
decode/NMS head: six int16 outputs, a 64-channel DFL box map and a class map
per stride (8, 16, 32). Decoding is the camera's job. The time is one run of
the whole network on an NT98566, measured; the memory is the arena the camera
allocates from its media pool, weights (4.6 MB) and activations together.
Activation buffers whose lifetimes do not meet share memory (`emit.place`).

The plate model is lpr-world-v2, the one OpenIPC/sgsnpu-models and
svpnpu-models compile for their NPUs (`lpr-world-v2-onnx` in `sources.txt`):
one recognizer for Russian and Soviet-era, Dutch, German, Belgian, French,
Polish, Spanish, Italian and Chinese plates, a 90-glyph alphabet, and a
country head. It is a named set (`scripts/lpr_set.py`): `lpr-world-v2.json`,
its manifest, names its files and holds the alphabet, each country's plate
formats and the countries' codes; majestic loads the files it names (its
`lpr.model` setting picks a set). Built by `scripts/lpr.sh`. The STN's pooled
head (`lpr-world-v2-stn_head.bin`, named after its STN), the recognizer's
attention decoder and the country head run on the camera's CPU.

The recognizer is compiled whole (`scripts/rec_nt.py`). It reads the crop as
three streams of 128 steps -- the whole plate averaged two rows into one, the
top rows and the bottom rows, the last two through the same layers -- which
the original joins along the width. The engine joins along the channels only,
so each stream is an output pair of its own (`feat0`, `proj0`, ... in the
order they are joined) and the camera joins them, each at its own scale: the
same arithmetic. The two-row average is a stride-(2, 1) convolution, the kind
of layer the recognizer is made of; the row slices are views of the input,
at its scale (`quant.scales`); and the row layers' weights are in the arena
once, for both rows (`emit.Arena`). Before lpr-world-v2 the recognizer was
compiled as one half and run twice; majestic still runs such a model that way.
All three take the camera's own BT.601 Y, U, V, less 128:
the spotter's first layer, which would have turned RGB into exactly that, is
left out (`ir.drop_input_yuv`).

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

    ir.py      ONNX -> layers the engine can run: Conv with its LeakyReLU or
               ReLU and a residual Add fused in, before or after the
               activation; MaxPool; Resize; Concat, which costs nothing (each
               input is written into its slice of one buffer); Slice as a view
               (rows at a step, columns, channels), also nothing. What the
               engine has no layer for is rewritten into what it has:
               depthwise convolutions as dense ones, a stride (2, 1) as stride
               1 and a view, a mean over rows as 3x1 convolutions, a 1x13
               kernel as two 1x7s over zero margins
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
int8 against FP32 on the other 104 (`scripts/eval.py`, into `out/eval.md`);
then builds the plate networks (`scripts/lpr.sh`), calibrated on 300
synthetic plates pasted into coco128 pictures and checked on 300 others
(`scripts/lpr_eval.py`, into `out/lpr_eval.md`) as xmnpu-models checks its
own; and writes each model's `.json`.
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
