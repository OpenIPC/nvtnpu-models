# nvtnpu-models

Networks compiled for the CNN engine of Novatek's NT9856x (NA51089: NT98562,
NT98566) camera SoCs, for majestic's object detection and licence-plate
reading on OpenIPC firmware, and the same engine in the NA51103 (NT98332)
recorders, with a compiler of this repository's own (`nvtc/`).

| model | input | what | engine time | memory |
|---|---|---|---|---|
| `yolov8n.nvtm` | 640x384 planar RGB | person, bicycle, car, motorcycle, bus, truck, cat, dog | 15.3 ms | 7.8 MB |
| `lpr-spotter-v13b.nvtm` | 416x256 Y, U, V | licence plates, as oriented boxes | 6.3 ms | 2.9 MB |
| `lpr-world-v2-stn.nvtm` + `lpr-world-v2-stn_head.bin` | 130x70 Y, U, V | where on a plate's crop its characters are | 0.14 ms | 0.1 MB |
| `lpr-world-v2-rec.nvtm` + `lpr-world-v2-dec.bin` | 128x64 Y, U, V | the plate's text, and with `lpr-world-v2-region.bin` its country | about 18 ms | 9.7 MB |
| `yunet-160x160.nvtm` | 160x160 planar RGB | faces on the top of a person's box: box, score, five landmarks | 1.58 ms (NT98332) | 1.0 MB |
| `yunet-320x192.nvtm` | 320x192 planar RGB | faces in a whole frame: box, score, five landmarks | 3.61 ms (NT98332) | 1.5 MB |
| `sface-112.nvtm` | 112x112 planar R, G, B, less 128 | a face aligned by its five landmarks: a 128-d embedding, compared by cosine | 17.2 to 17.8 ms (NT98332) | 23.2 MB |

Measured on an NT98566 (majestic, stored looks): the three plate networks
take 25.0 ms of engine a look together, against 19.5 ms with v1's half
recognizer run twice; the spotter's and the STN's times are v1's, their
shapes unchanged, so the whole recognizer is the rest. The face detectors
were checked and timed on an NT98332 (NA51103, the recorders), whose CNN is
the same, with nothing else on it (`nvtm_run`'s time of one run, the median
of 200); not yet on an NT9856x camera, so they are the recorders' for now
(`HARDWARE.md`). The face recognizer was run on an NT98332 by OpenIPC/vigil's
recorder, 17.2 to 17.8 ms a face (the CNN, its cache work and the copy in).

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

The face detector is OpenCV's YuNet (opencv_zoo's `face_detection_yunet`,
`face_detection_yunet_2023mar.onnx` in `sources.txt`, MIT), 53,112
parameters of plain convolutions and ReLU, at two sizes (`models.txt` has
why): 160x160 for the top of a person's box (`scripts/yunet_crops.py`'s
`head_crop` is the square it is calibrated and checked on), the second stage
after yolov8n, and 320x192 for a whole frame. Exported by
`scripts/yunet_export.py` without its Transpose, Reshape and Sigmoid
tails: twelve int16 maps, for each stride s of 8, 16 and 32 at
`H/s x W/s`:

| output | maps | what (value = element x the tensor's scale) |
|---|---|---|
| `cls_s` | 1 | face logit |
| `obj_s` | 1 | objectness logit; the score is `sqrt(sigmoid(cls) * sigmoid(obj))` |
| `bbox_s` | 4 | at column c, row r: centre `((c + b0) s, (r + b1) s)`, size `(e^b2 s, e^b3 s)` |
| `kps_s` | 10 | right eye, left eye, nose tip, right and left mouth corner: `((c + k2i) s, (r + k2i+1) s)` |

in input pixels, then NMS (0.3); OpenCV's `FaceDetectorYN` decode, the
sigmoids moved out of the network. `scripts/yunet_eval.py`'s `decode()` is
the reference (it gives OpenCV's faces to 1e-4 pixel on the float model),
and each model's `.json` has the same in its `decode` block with every
output's shape and scale (`outputs`); the scales are per build, so a
camera reads them from the `.nvtm` (`FORMAT.md`). The network takes the
engine's planar R, G, B as 0..1 like yolov8n: YuNet's own input, B, G, R as
0..255, is folded into its first layer.

The face recognizer is OpenCV's SFace (opencv_zoo's
`face_recognition_sface`, `face_recognition_sface_2021dec.onnx` in
`sources.txt`, Apache-2.0): a MobileNet of 3x3 depthwise and 1x1
convolutions with a PReLU after each, and a fully connected layer from its
last 1024 x 7 x 7 map to 128 values. Built by `scripts/sface.sh`,
exported by `scripts/sface_export.py`:

- its input, a face aligned to the ArcFace five-point template from
  YuNet's landmarks (`scripts/sface_crops.py`'s `align()`, which equals
  OpenCV's `FaceRecognizerSF::alignCrop`), as the engine's signed input:
  planar R, G, B, each pixel less 128;
- each PReLU, a slope a channel where the engine has one a layer, a layer
  of its own: `z + (1 - a) relu(-z)`, the residual form the engine runs in
  one pass (`relu(-z)` its pre-activation, `z` the added input);
- the BatchNorms, Flatten and fully connected layer one 7x7 convolution
  over the whole map, which nvtc runs as seven 1x7 passes, one a row, each
  adding the last one's int16 sum (`ir.lower`);
- each channel scaled up between two dense convolutions and down in the
  second one's weights, which computes the same, so that int8 keeps its
  small channels (SFace's differ in range a hundredfold): without it, the
  int8 embeddings' cosine to FP32 was 0.987 on the COCO faces, least 0.950;
- a depthwise convolution is the engine's dense one with its weights on the
  diagonal (`ir.load`), which costs channels x channels; SFace's are cut by
  channels into a dense convolution a slice (`ir.lower`, `compile.py`'s
  dw-chunk) until each costs at most 58M (3x3) or 30M (1x1) multiply-adds,
  which keeps the program within the 255 blocks `ll.py` allows: 143 layers
  in 202 blocks, 1.93G multiply-adds as the engine runs them (yolov8n's
  2.43G take 15.3 ms).

The one output, `embedding`, is 1 x 128 x 1 x 1 int16; times its scale
(the tensor table's), it is SFace's embedding. The recorder divides it by
its length and compares two by their dot product, the cosine; OpenCV
takes 0.363 and up as the same person. Its `.json` has the template and
all of this in its `decode` block. On an NT98332 (OpenIPC/vigil's recorder,
six faces of the eval set aligned by `sface_crops.py`), its embeddings came
out within cosine 0.989 to 0.997 of FP32's, mean 0.993, at 17.2 to 17.8 ms
a face, which runs the two things it is the first network to do: the
pre-activation as a plain ReLU and 1x7 passes over one row of a 7-wide map
(`HARDWARE.md`). The memory is
mostly weights (21.5 MB, the fully connected layer's 9.6 MB of them);
that layer could run on the CPU instead (6.4M multiply-adds a face) if
the arena is too big.

It is calibrated on deepface's test portraits (serengil/deepface, MIT,
`tests/unit/dataset` at a pinned commit, each picture by its sha256 in
`sources.txt`), faces with names, with deepface's list of pairs of them,
the same person or not: every third portrait calibrates, the rest are
checked with those pairs, and so are the faces of the COCO128 eval pictures
at least 32 pixels wide (`scripts/sface_crops.py`, `scripts/sface_eval.py`,
into `out/sface_eval.md`). It fails if int8's embeddings' cosine to FP32's
averages under 0.98 or is under 0.95 for a face, or if it tells the pairs
apart at 0.363 worse than FP32 by 0.02. The portraits are downloaded by the
build and used there only: the `.nvtm` holds the scales they gave, no
picture, and none is in this repository or a release. They are optional:
a build that cannot fetch all of them (`scripts/fetch.sh` leaves them out)
calibrates on the faces of the COCO128 calibration pictures, seven, and
checks without pairs, which its table shows as "-" (cosine to FP32 0.9926,
least 0.9832 on the 25 COCO faces).

| model | faces, COCO + portraits | cosine int8 to FP32, mean | least | pairs, same + different | same person: least / median | different: median / most | told apart at 0.363, FP32 / int8 | FP32 to the original |
|---|---|---|---|---|---|---|---|---|
| sface-112.nvtm | 25 + 41 | 0.9944 | 0.9773 | 24 + 112 | 0.268 / 0.711 | 0.119 / 0.337 | 0.956 / 0.956 | 0.9998 |

The last column is the export's own change, FP32 against the published
SFace: its three PReLU slopes above 1 (at most 1.12) taken as 1, and the
padding at pixel 128, not 127.5.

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
               depthwise convolutions as dense ones (cut by channels when
               dear), a stride (2, 1) as stride
               1 and a view, a mean over rows as 3x1 convolutions, a 1x13
               kernel as two 1x7s over zero margins, an Add of two tensors as
               an identity 1x1 convolution with the other added, a K x K
               kernel over a whole K x K map as K 1xK passes; a layer whose
               weights would not fill whole 64-bit words reads zero channels
               more (the 1x1 before it makes them)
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
own; the face detectors, the 160x160 calibrated on the tops of the persons
labelled in those 24 images and checked on those of the other 104, the
320x192 on the images whole (`scripts/yunet_eval.py`, into
`out/face_eval.md`); the face recognizer (`scripts/sface.sh`, into
`out/sface_eval.md`, above); and writes each model's `.json`.
The int8 side is the simulator, so the check is what the camera computes. A
model fails it if int8 loses more than 0.015 mAP50-95 against FP32 on the
images' labels, or if more than 5% of the confident detections (score 0.5, at
IoU 0.6) of either side have no counterpart on the other (scoring at least
0.4 there: a box found on both sides at 0.51 and 0.49 is not a loss).
A face detector has no labels to score on (COCO has none for faces): FP32's
faces are the reference, matched one to one, and it fails if the faces
either side finds at score 0.6 with none on the other at IoU 0.5 (scoring at
least 0.5 there) number more than 5% of FP32's, or if FP32 finds fewer than
10.

Measured on a local build of this commit (the release notes carry each
release's own):

| model | images | FP32 mAP50 / 50-95 | int8 mAP50 / 50-95 | unmatched at score 0.5, IoU 0.6 |
|---|---|---|---|---|
| yolov8n.nvtm | 104 | 0.595 / 0.437 | 0.593 / 0.435 | 2 of 110 |

| model | pictures | FP32 faces | int8 faces | recall | precision | unmatched | box IoU | score diff, max | landmarks, of the face's width |
|---|---|---|---|---|---|---|---|---|---|
| yunet-160x160.nvtm | 120 | 70 | 71 | 0.986 | 0.972 | 0 of 70 | 0.953 | 0.069 | 0.024 |
| yunet-320x192.nvtm | 104 | 33 | 30 | 0.909 | 1.000 | 0 of 33 | 0.956 | 0.085 | 0.021 |

The pictures are 120 person crops of the 104 images for the 160x160, the
104 images for the 320x192. Recall: FP32's faces at score 0.6 that int8
finds at 0.6 too (IoU 0.5); precision: the other way round; box IoU, score
and landmarks are those of the faces both find, the landmarks' mean distance
from FP32's as a share of the face's width. The three faces the
320x192's recall misses, int8 scores 0.5 to 0.6.

The build is reproducible: the same commit gives the same `.nvtm` bytes
(checked on every pull request). Releases are made only by the `release`
workflow, run by hand.

## Running a model

`FORMAT.md`: load the arena, relocate, write the input, one ioctl to
`kdrv_ai.ko`. No other part of the vendor's AI stack is needed.

## Licence

AGPL-3.0 (`LICENSE`). The YuNet weights the face detectors are compiled
from are MIT (Copyright (c) 2020 Shiqi Yu): its notice, opencv_zoo's
`models/face_detection_yunet/LICENSE` at the pinned revision, is
`licenses/yunet-LICENSE`, released beside the models as
`yunet-LICENSE.txt`. The SFace weights the face recognizer is compiled from
are Apache-2.0: opencv_zoo's `models/face_recognition_sface/LICENSE` at the
pinned revision is `licenses/sface-LICENSE`, released as
`sface-LICENSE.txt`. deepface's test portraits (in its MIT repository; this
one claims no rights to them and passes none on) are only downloaded by the
build to calibrate and check the face recognizer: no picture of them is in a model,
in this repository or in a release.
