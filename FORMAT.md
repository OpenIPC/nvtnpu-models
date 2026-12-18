# The .nvtm file, and how to run it

A `.nvtm` is a compiled network for the NT9856x CNN engine. It holds the
constant part of one memory arena (weights, BN words and the engine's program)
and says where the input goes and where the outputs come out. A loader needs
nothing else about the network.

## Layout

All integers little-endian.

    header      "NVTM", u32 version (1), u32 arena size, u32 program offset,
                u32 program size, u32 tensors, u32 blobs, u32 relocations
    tensors     per tensor (48 bytes): char name[32], u32 arena offset,
                u16 C, u16 H, u16 W, u8 bytes per element, u8 flags, f32 scale
    blobs       per blob: u32 arena offset, u32 size, the bytes, padded to 4
    relocations u32 each: arena offset of a program command to relocate,
                bit 31 set for a jump

Tensor flags: 1 the network's input, 2 signed elements, 4 an image (planar
uint8 R, G, B), 8 (on a signed input) its planes are Y, U, V. Each tensor is
planar `C x H x W` at its offset. The value an element stands for is
`element * scale`. The input is one of:

- flags 1 | 4, scale 1/255: R, G, B as uint8 (yolov8n);
- flags 1 | 2, scale 1/128: int8 pixel - 128, the network's (pixel - 128) /
  128 (the plate STN and recognizer: the crop's Y, U, V less 128; the face
  recognizer: the aligned face's R, G, B less 128);
- flags 1 | 2 | 8, scale 1/128: int8 Y, U, V less 128, BT.601 full range,
  chroma spread to full size: a network whose own first layer turned RGB into
  that, with the layer left out (the plate spotter), so the camera's NV12
  goes in as it is.

The outputs are int16 maps, each element times its tensor's scale the
network's value; what they mean is the model's (README.md). The scales are
the calibration's and change from build to build, so a loader takes them
from this table, not from a constant: a face detector's twelve maps
(`yunet-*.nvtm`), decoded on the CPU, are an example (`scripts/yunet_eval.py`,
each model's `.json`).

## Running it

1. Allocate one physically contiguous, DMA-able buffer of `arena size` bytes
   (on OpenIPC, from the HDAL memory pool) and zero it.
2. Copy every blob to its offset.
3. Relocate, with `pa` the buffer's physical address: for a plain entry add
   `pa` to the u32 at that offset (the low word of an update command); for a
   jump (bit 31) add `pa << 8` to the u64 there.
4. Per frame: write the input planes at the input tensor's offset, clean the
   cache over the arena, run the program, invalidate, read the outputs.

Running the program takes `kdrv_ai.ko` and `/dev/nvt_ai_module0`, and no
other part of the vendor's AI stack. These are the ioctls, with the structures
of the driver's `ai_ioctl.h` (`'M'` type, 4-byte argument size encoded):

    AI_IOC_SET_MAP_ADDR  0xc0044d13  {user_pa, user_va, kernel_pa, kernel_va}, net 0
    AI_IOC_ENG_INIT      0xc0044d15
    AI_IOC_OPEN          0xc0044d07  engine 0 (CNN)
    AI_IOC_SET_MODE      0xc0044d0a  {mode 1 (linked list), engine 0, net 0}
    AI_IOC_SET_LL        0xc0044d0c  {head, 1 head, engine 0, net 0}
    AI_IOC_TRIGGER       0xc0044d10  {not non-blocking, timeout ms, no ISR}, engine 0, net 0
    AI_IOC_CLOSE         0xc0044d08
    AI_IOC_ENG_UNINIT    0xc0044d16

The ll head is `{mode 1, kernel virtual address of the program, program size,
engine 0}`; the driver turns that address into a physical one itself. Its own
pointer must lie in the mapped buffer (the driver converts it from user to
kernel space with the SET_MAP_ADDR mapping), so a loader keeps the head in a
few bytes of the same allocation, outside the arena. On OpenIPC's NT98566 the
HDAL pool's kernel mapping is in `/proc/hdal/comm/info`
(`DDR1: paddr = ..., vaddr = ...`).

The trigger blocks until the program ends: 15.3 ms for yolov8n at 640x384.
