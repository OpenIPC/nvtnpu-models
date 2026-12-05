"""Lower the quantized IR to buffers and one chained LL program (see FORMAT.md).

Every tensor is a planar C x H x W buffer in one arena; the members of a
Concat are written straight into their channel slices of its buffer. Each
hardware layer is cut into stripes of output rows that fit the engine's
per-pass limits (HARDWARE.md), and every stripe is one LL block.
"""
import struct

import os

import numpy as np

from . import ll
from .quant import bnwords

IN_LIMIT = 129024                    # bytes of input one pass may read
KSEL = {(11, 11): 0, (7, 7): 1, (5, 5): 2, (3, 3): 3, (1, 1): 4, (9, 9): 11}
POOL_K = {2: 0, 3: 1, 4: 2, 5: 3}


def pack12(vals):
    """Signed 12-bit weights, LSB first, as the engine's uncompressed weight stream."""
    v = np.asarray(vals, dtype=np.int64).ravel() & 0xfff
    bits = ((v[:, None] >> np.arange(12)) & 1).astype(np.uint8).ravel()
    bits = np.concatenate([bits, np.zeros((-len(bits)) % 8, np.uint8)])
    return np.packbits(bits, bitorder='little').tobytes()


def rows_ok(k, H, W, C, image):
    """Can one pass take H input rows of a W-wide, C-channel tensor through a k x k layer?"""
    g = 2 if k == 1 else 4
    Hg = -(-H // g) * g                  # the engine sizes its tiles in groups of g rows
    if C * Hg * W > IN_LIMIT:
        return False
    if image:
        return Hg * W <= 40960      # rounded rows too: the plate spotter's 416-wide input was refused until they were
    if k == 1:
        return -(-C // 64) * Hg * W <= 2048  # 1x1 walks input channels in groups of 64
    return Hg * W <= 4096


class Arena:
    def __init__(self):
        self.size = 0
        self.blobs = []                  # (offset, bytes): the constant part of the arena

    def alloc(self, n, data=None, align=0x100):
        off = -(-self.size // align) * align
        self.size = off + n
        if data is not None:
            self.blobs.append((off, bytes(data)))
        return off


def shapes(nodes, inp, shape):
    shp = {inp: (shape[1], shape[2], shape[3])}
    for n in nodes:
        C, H, W = shp[n.ins[0]]
        if n.kind == 'conv':
            k = n.W.shape[2]
            shp[n.out] = (n.W.shape[0], (H + 2 * n.pad - k) // n.stride + 1, (W + 2 * n.pad - k) // n.stride + 1)
        elif n.kind == 'maxpool':
            shp[n.out] = (C, (H + 2 * n.p - n.k) // n.s + 1, (W + 2 * n.p - n.k) // n.s + 1)
        elif n.kind == 'resize':
            shp[n.out] = (C, 2 * H, 2 * W)
        elif n.kind == 'concat':
            shp[n.out] = (sum(shp[i][0] for i in n.ins), H, W)
    return shp


def place(nodes, shp, outs, A, inp):
    """tensor -> (arena offset of channel 0, C, H, W, bytes per element).

    A Concat's inputs are slices of its buffer. Buffers share memory when their
    lifetimes do not meet: a buffer lives from the first layer that writes into
    it to the last that reads from it, both ends included, so no layer's output
    ever overlaps one of its own inputs. The network's input and outputs live
    for the whole run."""
    member = {}
    for n in nodes:
        if n.kind == 'concat':
            for i in n.ins:
                assert i not in member, ('tensor in two concats', i)
                member[i] = n.out

    def root(t):
        while t in member:
            t = member[t]
        return t

    birth, death = {}, {}
    for idx, n in enumerate(nodes):
        if n.kind == 'concat':
            continue
        r = root(n.out)
        birth[r] = min(birth.get(r, idx), idx)
        death[r] = max(death.get(r, idx), idx)
        for i in n.ins:
            ri = root(i)
            death[ri] = max(death.get(ri, idx), idx)
    end = len(nodes)
    # NVTC_SEPARATE=1: every buffer lives the whole run, so a camera's run
    # leaves every tensor to compare with the simulator (debugging only)
    keep = list(set(birth) | set(death)) if os.environ.get('NVTC_SEPARATE') else [inp] + list(outs)
    for t in keep:
        birth[root(t)], death[root(t)] = -1, end
    size = {}
    for t, (C, H, W) in shp.items():
        if t not in member:
            size[t] = C * H * W * (2 if t in outs else 1)
    base = -(-A.size // 0x100) * 0x100
    placed, off = [], {}
    for t in sorted(size, key=lambda t: (-size[t], t)):
        live = sorted((o, o + size[u]) for u, o in placed
                      if birth[u] <= death[t] and birth[t] <= death[u])
        o = 0
        for lo, hi in live:
            if o + size[t] <= lo:
                break
            o = max(o, -(-hi // 0x100) * 0x100)
        off[t] = o
        placed.append((t, o))
    A.size = base + max((off[t] + size[t] for t in size), default=0)
    loc = {}
    for t in size:
        C, H, W = shp[t]
        loc[t] = (base + off[t], C, H, W, 2 if t in outs else 1)
    # outermost first, so a Concat that feeds another has its slice before its own inputs are placed
    for n in reversed(nodes):
        if n.kind == 'concat':
            c0 = 0
            for i in n.ins:
                C, H, W = shp[i]
                loc[i] = (loc[n.out][0] + c0 * H * W, C, H, W, 1)
                c0 += C
    return loc


def stripes(need, HO, k, W, C, image):
    spans, o0 = [], 0
    while o0 < HO:
        o1 = HO
        while not rows_ok(k, need(o0, o1)[1] - need(o0, o1)[0], W, C, image):
            o1 -= 1
            assert o1 > o0, 'no stripe fits'
        spans.append((o0, o1))
        o0 = o1
    return spans


def emit(nodes, q, inp, shape, outs):
    """Returns (arena, tensor locations, shapes, layers, per-node stripe counts)."""
    A = Arena()
    shp = shapes(nodes, inp, shape)
    loc = place(nodes, shp, outs, A, inp)
    layers, counts, ident = [], [], {}
    for n in nodes:
        if n.kind == 'concat':
            continue
        xo, C, H, W, _ = loc[n.ins[0]]
        yo, CO, HO, WO, yb = loc[n.out]
        image = n.ins[0] == inp
        if n.kind == 'conv':
            qq = q[n.out]
            k, s, p = n.W.shape[2], n.stride, n.pad
            wbits = qq.wq.size * 12
            assert wbits % 64 == 0, ('weight stream not a multiple of 64 bits', n.out)
            a_w = A.alloc(wbits // 8, pack12(qq.wq))
            a_bn = A.alloc(8 * CO, b''.join(struct.pack('<Q', w) for w in bnwords(qq)))

            def need(o0, o1, s=s, p=p, k=k):
                i0, i1 = o0 * s - p, (o1 - 1) * s - p + k
                return max(i0, 0), min(i1, H), i0 < 0, i1 > H
        elif n.kind == 'maxpool':
            # an identity 1x1 convolution feeding the pool on the out1 path
            k = 1
            if C not in ident:
                w = np.eye(C, dtype=np.int64).reshape(C, C, 1, 1)
                ident[C] = (A.alloc(C * C * 12 // 8, pack12(w)), A.alloc(8 * C, bytes(8 * C)))
            a_w, a_bn = ident[C]
            wbits = C * C * 12

            def need(o0, o1, n=n):
                i0, i1 = o0 * n.s - n.p, (o1 - 1) * n.s - n.p + n.k
                return max(i0, 0), min(i1, H), i0 < 0, i1 > H
        else:                                  # resize: nearest x2 in scale-up mode
            k = 1
            if ('bn', C) not in ident:
                ident[('bn', C)] = A.alloc(8 * max(C, 64), bytes(8 * max(C, 64)))
            a_bn = ident[('bn', C)]

            def need(o0, o1):
                return o0 // 2, (o1 + 1) // 2, False, False
        spans = stripes(need, HO, k, W, C, image)
        if n.kind == 'resize':
            assert len(spans) == 1, ('resize needs stripes', n.out)
        for o0, o1 in spans:
            i0, i1, pt, pb = need(o0, o1)
            L = ll.Layer()
            L.set(WIDTH=W, HEIGHT=i1 - i0, CHANNEL=C, DRAM_OFSI0=W, DRAM_OFSI1=H * W,
                  IN_ISIMAGE=int(image), IN_SIGNEDNESS=0 if image else 1,
                  # without it the engine takes the planes as packed at the stripe's height
                  IN_IS_VSTRIPE=int(len(spans) > 1))
            L.addr(0x010, xo + i0 * W)
            L.addr(0x034, a_bn)
            L.addr(0x038, a_bn)
            if n.kind == 'conv':
                L.addr(0x030, a_w)
                L.set(CONV_SETNUM=CO, CONV_KERSEL=KSEL[(k, k)], FCD_ENC_BIT_LENGTH=wbits, CONV_STRIDE={1: 0, 2: 1}[s],
                      CONV_LEFT_PAD=int(p > 0), CONV_RIGHT_PAD=int(p > 0), CONV_TOP_PAD=int(pt), CONV_BOTTOM_PAD=int(pb),
                      CNN_BNSCALE_EN=1, SCALE_SHIFT_ALPHA=qq.SA, SCALE_SHIFT_B=qq.SB, CONV_SHIFT_B=qq.CSB,
                      OUT0_BITDEPTH=int(yb == 2), DRAM_OFSO0=WO * yb, DRAM_OFSO1=HO * WO * yb)
                if qq.act and n.res:
                    L.set(CNN_PREACT_EN=1, PRE_RELU_LEAKY_VAL=qq.act[0], PRE_RELU_LEAKY_SHIFT=qq.act[1])
                elif qq.act:
                    L.set(CNN_ACT_EN=1, RELU_LEAKY_VAL0=qq.act[0], RELU_LEAKY_SHIFT0=qq.act[1])
                if n.res:
                    L.addr(0x03c, loc[n.res][0] + o0 * WO)
                    L.set(CNN_ELTWISE_EN=1, ELTWISE_COEFF1=qq.c1, ELTWISE_SHIFT1=qq.s1,
                          DRAM_OFSI2=WO, DRAM_OFSI3=HO * WO)
                L.addr(0x044, yo + o0 * WO * yb)
            elif n.kind == 'maxpool':
                L.addr(0x030, a_w)
                L.set(CONV_SETNUM=C, CONV_KERSEL=4, FCD_ENC_BIT_LENGTH=wbits, OUT0_EN=0, OUT1_EN=1, OUT1_BITDEPTH=0,
                      CNN_POOL_EN=1, POOL_KERSIZE=POOL_K[n.k], POOL_STRIDE=n.s - 1, POOL_OUT_CAL_TYPE=1,
                      POOL_LEFT_PAD=int(n.p > 0), POOL_RIGHT_PAD=int(n.p > 0), POOL_TOP_PAD=int(pt), POOL_BOTTOM_PAD=int(pb),
                      DRAM_OFSO2=WO, DRAM_OFSO3=HO * WO)
                L.addr(0x048, yo + o0 * WO)
            else:
                L.set(CNN_MODE=2, SCALE_UP_RATE=1, CNN_CONV_EN=0, OUT0_BITDEPTH=0, DRAM_OFSO0=WO, DRAM_OFSO1=HO * WO)
                L.addr(0x044, yo + o0 * WO)
            layers.append(L)
        counts.append(len(spans))
    return A, loc, shp, layers, counts
