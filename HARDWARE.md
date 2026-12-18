# The NT9856x CNN engine, as measured

Everything nvtc's simulator (`nvtc/sim.py`) and emitter (`nvtc/emit.py`) assume
about the engine, and how each fact was established. All of it was measured on
an NT98566 (NA51089) camera running OpenIPC, except two things the face
detectors added, measured on an NA51103 only (below), by programming the engine directly
with linked-list programs (`nvtc/ll.py`) through the kernel driver `kdrv_ai.ko`
alone, and comparing its output with numpy on random data. A rule is in this
file only if every test of it was bit-exact.

The compiled yolov8n (`models.txt`) is the end-to-end check, in one engine run
of 15.3 ms at 640x384:

- with a buffer per tensor (15.1 MB of arena), all 89 tensors of the network
  equalled the simulator's, byte for byte, for every image tried;
- with buffers shared by lifetime (7.8 MB, what is built and released), the
  intermediate tensors are overwritten during the run, so only the six outputs
  are left to compare: they equal the simulator's byte for byte on three
  coco128 images (000000000328, 000000000536, 000000000623). The layers and
  their arithmetic are those of the first build; only the offsets moved.

The licence-plate networks (`scripts/lpr.sh`) were checked the same way,
every tensor of a buffer-per-tensor build and then the outputs of the shared
one, on synthetic plates: the spotter (6.3 ms, its input Y, U, V), the STN's
convolutions (0.14 ms) and the recognizer's half (5.3 ms; it runs twice a
plate). The tests below that name a shape were each a network of one or two
layers, built for the one question.

The NA51103 (NT98332, the recorders) has the same CNN. On one running
OpenIPC's open AI driver (opennovatek's `open_kdrv_ai`, its `tools/nvtm_run`
running a `.nvtm` through the driver's user link-list commands), the
released `yolov8n.nvtm` gave all six outputs equal to the simulator's
(opennovatek's `docs/ai.md`), and the face detectors (`models.txt`) were
checked the same way on their shared-buffer builds: all twelve outputs of
`yunet-160x160.nvtm` equalled the simulator's, byte for byte, on four
coco128 person crops (000000000241, person 4; 000000000308, 2;
000000000536, 2; 000000000136, 0, which has no face), in 1.58 ms a run,
and those of `yunet-320x192.nvtm` on three coco128 pictures (000000000308,
000000000395, 000000000536), in 3.61 ms (the CNN at 600 MHz, nothing else
on it). Two things only YuNet has were measured by these runs, and on
the NA51103 only, not yet on an NT9856x: an eltwise add with no activation
after it, its other input int8 (the neck's sums, as identity 1x1
convolutions: `ir.load`'s Add), and layers whose input has zero channels
with zero weights (`ir.pad_streams`). Until they are, the face detectors
are checked on the recorders, not on the cameras.

The face recognizer (`sface-112.nvtm`) was run on an NT98332 by
OpenIPC/vigil's recorder, through the same driver: six aligned faces of
its eval set came out within cosine 0.989 to 0.997 of FP32's embeddings
(mean 0.993; the simulator's over all 66 eval faces, 0.994), in 17.2 to
17.8 ms a face, the CNN's run with its cache work and the copy in. That
is the first run on silicon of what only it does: a pre-activation that is
a plain ReLU (slope 0) with an int8 eltwise input, a channel slice of the
same tensor the layer reads (its PReLUs); 1x7 passes over one row of a
7 x 7 map, read through the channel strides, adding the last pass's int16
sum (its fully connected layer); and 143 layers in one program. Its
outputs were compared with FP32's, not with the simulator's byte for byte,
and the six faces ran through a build calibrated on deepface's portraits
and the COCO faces together (`README.md`), whose program is the same and whose scales
differ (simulator: cosine 0.9946 against this build's 0.9944).

## Data

- Feature maps are planar: channel `c`, row `y`, column `x` of a `C x H x W`
  tensor is at `base + c * channel_stride + y * line_stride + x * bytes`. Both
  strides are registers, so a layer can read or write a channel slice of a
  bigger buffer: that is how Concat costs nothing.
- Elements are int8 or int16, signed or not (`IN_SIGNEDNESS`, `OUT0_BITDEPTH`,
  ...). Image mode (`IN_ISIMAGE`) takes up to four uint8 planes; a network
  can as well take a signed int8 input in the ordinary mode (pixel - 128),
  whose zero padding is then the trained network's zero.
- The strides are used only when the engine is told to. Without
  `IN_IS_HSTRIPE` it steps from row to row by the width, whatever the line
  stride says (a view of every other row read rows 0..7 instead). Without
  `IN_IS_VSTRIPE` it takes the channels, read and written, as packed at the
  pass's height: an output meant for 142-byte channels was written at 128,
  image mode included. With both, a layer can read a view of a tensor (rows at
  a step, a window of columns, a slice of channels) and write into a buffer
  with zero columns beside each row (the margins a 1 x k kernel split in two
  reads into).
- There is no grouped or depthwise convolution (none in the CNN's registers,
  nor in the NUE or NUE2): a group's weights go on the diagonal of a dense
  convolution, zero elsewhere, which sums the same.
- Weights are an uncompressed stream of signed 12-bit values, least
  significant bit first, in plain OIHW order:
  `k = ((oc * CI + ic) * KH + ky) * KW + kx`, as Caffe and ONNX store them,
  applied as cross-correlation. `FCD_ENC_BIT_LENGTH` is the stream's length in
  bits and must be a multiple of 64, or the engine stops with a bitstream
  error.
- Per output channel, one 64-bit word (`DRAM_SAI5`): bits 0-23 alpha (signed),
  24-35 mean, 36-47 BN bias, 48-59 conv bias (each signed 12-bit), 60-63
  unused. With more than 128 output channels the engine reads the conv bias
  from these words even with BN off, so a layer always gets one word per
  channel.

## Arithmetic

Every right shift rounds half away from zero. For one convolution layer, in
order (`nvtc/sim.py`'s `conv_layer` is this, and the tests fit no other order):

    acc = sum(w * x)
    v   = round(acc >> CONV_SHIFT_ACC)
    v   = round(v * CONV_OUT_SCALE >> CONV_OUT_SHIFT)
    v   = v + (conv_bias << CONV_SHIFT_B)
    v   = leaky(v)                                  if CNN_PREACT_EN
    v   = v - (mean << BATCHNORM_SHIFT_M)
    v   = round(v * alpha >> SCALE_SHIFT_ALPHA) + (bn_bias << SCALE_SHIFT_B)
    v   = round(round(v * c0 >> s0) + round(e * c1 >> s1) >> OUTSHF)   if CNN_ELTWISE_EN (MAX: mode 2)
    v   = clip16(round(v * ELTWISE_OUT_SCALE >> ELTWISE_OUT_SHIFT))
    v   = leaky(v)                                  if CNN_ACT_EN
    v   = round(v * OUT0_SCALE >> OUT0_SHIFT)
    out = clip8(round(v >> 8))  for int8 output, clip16(v) for int16

    leaky(v) = v >= 0 ? v : round(v * val >> (shift + 7))

The pre-activation sitting before alpha is what lets a residual block
(`x + leaky(conv(x))`, every C2f bottleneck) be one layer: its bias goes into
the conv-bias field, and since alpha is positive, `alpha * leaky(z) =
leaky(alpha * z)`. The second rounding of an int8 output (once at the output
scale, once for the byte) is real: modelled with one rounding, values at
x.498 came out one off.

The eltwise input (`e`) is `DRAM_SAI7`, with its own strides (`DRAM_OFSI2/3`).

## Pooling, upsampling

- Pooling runs on the out1 path (`OUT1_EN`, `DRAM_SAO1`) after the
  convolution: an identity 1x1 convolution in front makes a plain pool. Max
  pooling with kernel 2 to 5 (`POOL_KERSIZE` 0..3), stride 1 or 2, measured
  for 2x2/2, 3x3/1, 3x3/2 and 5x5/1. A pad bit per side pads `(k - 1) / 2`,
  so 5x5 stride 1 pad 2, SPPF's pool, is one layer. int8 out1 carries the
  value as is.
- `CNN_MODE = 2` is a nearest upsample by 2, 4 or 8 (`SCALE_UP_RATE` 1..3);
  the convolution is skipped.
- Convolution padding is likewise a bit per side meaning `k // 2` of that
  axis's kernel. Measured: 1x1 and 3x3 at stride 1 and 2, 5x5 at stride 1, up
  to 2048 output channels; 1x7, 3x1 and 5x1 at stride 1.
- `CONV_KERSEL` names its non-square kernels width x height: the driver's
  `KERSZ_7_1` is one row high and seven wide. Taken the other way round they
  were all wrong; swapped, all bit-exact.
- The eltwise input can be 16-bit (`ELTWISE_INPUT_BIT_DEPTH`): a layer adds
  another's int16 result, so a layer too big for one pass can be split by
  input channels and its partial sums added up in 16 bits.

## One pass at a time: stripes

The engine refuses ("Illegal input size") and writes garbage when one pass
reads too much. With `H` the input rows of the pass and `Hg` those rounded up
to 4 (3x3) or 2 (1x1):

- `C * Hg * W <= 129024` bytes of input;
- 3x3: `Hg * W <= 4096`;
- 1x1: `ceil(C / 64) * Hg * W <= 2048` (it walks input channels 64 at a time);
- image mode: `Hg * W <= 40960`, the rows rounded up too (the plate spotter's
  416-wide input was refused, and 3% of its outputs wrong, until they were);
- a k x 1 kernel: `C * Hg * W <= 65536` (128 channels of 4 x 128 pass, 144
  are refused); a 1 x k kernel's rows group by 2, as 1x1's;
- a kernel taller than the rows it reads is refused (5x1 over 4 rows);
- a pass reading a view through its strides counts 4 rows of each channel's
  stride, whatever its own height: 224 channels of 142-byte rows pass, 240
  are refused, even for a pass one row high.

A bigger layer is cut into stripes of output rows, each reading its own input
rows with a halo, the top and bottom pad bits set only at the tensor's edges.
A striped layer needs `IN_IS_VSTRIPE`: without it the engine ignores the
channel strides and takes the planes as packed at the stripe's height.

## Linked lists

    update   (8 << 60) | (byte_enable << 44) | (register << 32) | value
    next     (2 << 60) | (address << 8) | table
    null     table

Addresses inside a program are physical. Every stripe of every layer is one
block of updates ending in a jump to the next, so a whole network is one
trigger; the driver only wants the program's kernel virtual address
(FORMAT.md).

## Not measured yet

The sigmoid/tanh lookup-table activation, average and global pooling (a mean
over rows is lowered to 3 x 1 convolutions instead), stripe limits for pooling
and upsampling layers bigger than yolov8n has (the emitter refuses to stripe
an upsample), CONV_SHIFT_ACC above 4, the other non-square kernels (1x3, 1x5,
7x1), and the NUE (fully connected) and NUE2 (preprocessing) engines.
