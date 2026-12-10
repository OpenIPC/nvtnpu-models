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
from . import ir
from .quant import bnwords

IN_LIMIT = ir.IN_LIMIT               # bytes of input one pass may read
# CONV_KERSEL by (kernel height, width). The driver's names (KERSZ_7_1, ...)
# are width x height: a 1-high, 7-wide kernel is KERSZ_7_1 (measured).
KSEL = {(11, 11): 0, (7, 7): 1, (5, 5): 2, (3, 3): 3, (1, 1): 4, (1, 7): 5, (7, 1): 6, (1, 5): 7, (5, 1): 8,
        (1, 3): 9, (3, 1): 10, (9, 9): 11}
POOL_K = {2: 0, 3: 1, 4: 2, 5: 3}


def pack12(vals):
    """Signed 12-bit weights, LSB first, as the engine's uncompressed weight stream."""
    v = np.asarray(vals, dtype=np.int64).ravel() & 0xfff
    bits = ((v[:, None] >> np.arange(12)) & 1).astype(np.uint8).ravel()
    bits = np.concatenate([bits, np.zeros((-len(bits)) % 8, np.uint8)])
    return np.packbits(bits, bitorder='little').tobytes()


# the non-square kernels HARDWARE.md has measured, at stride 1; KSEL's others are untested
MEASURED = {(1, 7), (3, 1), (5, 1)}


def rows_ok(kh, kw, H, W, C, image, row=None):
    """Can one pass take H input rows of a W-wide, C-channel tensor through a kh x kw layer?
    Rows group by 2 for a kernel one row high, by 4 otherwise; a 1 x k kernel
    is held to both the 1x1 and the 3x3 rules until measured apart. Rows read
    at a row offset wider than they are (IN_IS_HSTRIPE) count that offset, in
    groups of 4 whatever the kernel (measured: 224 channels of 142-byte rows
    pass, 240 do not)."""
    if kh > H:
        return False                     # refused (a 5x1 over four rows, measured)
    g = 2 if kh == 1 else 4
    Hg = -(-H // g) * g                  # the engine sizes its tiles in groups of g rows
    if C * Hg * W > IN_LIMIT:
        return False
    if row is not None and H > 1 and row != W and C * (-(-H // 4) * 4) * row > IN_LIMIT:
        return False
    if image:
        return Hg * W <= 40960      # rounded rows too: the plate spotter's 416-wide input was refused until they were
    if kh == 1 and -(-C // 64) * Hg * W > 2048:
        return False                     # 1x1 walks input channels in groups of 64
    if kw == 1 and kh > 1 and C * Hg * W > ir.TALL_LIMIT:
        return False                     # a k x 1 kernel reads half what 3x3 does
    return kw == 1 and kh == 1 or Hg * W <= 4096


class Arena:
    def __init__(self):
        self.size = 0
        self.blobs = []                  # (offset, bytes): the constant part of the arena
        self.shared = {}                 # bytes -> offset, of the constants one copy serves

    def alloc(self, n, data=None, align=0x100, share=False):
        """`share`: constant bytes the engine only reads (a layer's weights), one
        copy for every layer that has them -- a recognizer runs the same layers
        over its top and its bottom rows."""
        if share and data is not None and bytes(data) in self.shared:
            return self.shared[bytes(data)]
        off = -(-self.size // align) * align
        self.size = off + n
        if data is not None:
            self.blobs.append((off, bytes(data)))
            if share:
                self.shared[bytes(data)] = off
        return off


def shapes(nodes, inp, shape):
    return ir.shape_of(nodes, inp, shape)


def place(nodes, shp, outs, A, inp):
    """tensor -> (arena offset of its first element, C, H, W, bytes per
    element, bytes a row, bytes a channel).

    A Concat's inputs are slices of its buffer, and a view is a window of its
    source's (rows at a step, columns), so neither has a buffer of its own. A
    buffer that a view reads past the sides of has that many zero columns on
    each side (a margin), and lives for the whole run, so they stay zero.
    Buffers share memory when their lifetimes do not meet: a buffer lives from
    the first layer that writes into it to the last that reads from it, both
    ends included, so no layer's output ever overlaps one of its own inputs.
    The network's input and outputs live for the whole run."""
    member, alias = {}, {}
    for n in nodes:
        if n.kind == 'concat':
            for i in n.ins:
                assert i not in member, ('tensor in two concats', i)
                member[i] = n.out
        elif n.kind == 'view':
            alias[n.out] = n
    for i in member:
        # a view is an address in its source; nothing would fill the concat's slice
        assert i not in alias, ('a view into a concat needs a copy, which nvtc does not make', i)

    def root(t):
        while True:
            if t in member:
                t = member[t]
            elif t in alias:
                t = alias[t].ins[0]
            else:
                return t

    def col0(t):
        """the column of t's first one within its buffer's data"""
        c = 0
        while t in member or t in alias:
            if t in alias:
                c += alias[t].c0
                t = alias[t].ins[0]
            else:
                t = member[t]
        return c

    margin = {}
    for n in nodes:
        if n.kind == 'view':
            r, c = root(n.out), col0(n.out)
            m = max(0, -c, c + n.nc - shp[r][2])
            if m:
                margin[r] = max(margin.get(r, 0), m)

    birth, death = {}, {}
    for idx, n in enumerate(nodes):
        if n.kind in ('concat', 'view'):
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
    keep = list(set(birth) | set(death)) if os.environ.get('NVTC_SEPARATE') else [inp] + list(outs) + list(margin)
    for t in keep:
        birth[root(t)], death[root(t)] = -1, end
    size, eb = {}, {}
    w16 = ir.wide(nodes, outs)
    for t, (C, H, W) in shp.items():
        if t not in member and t not in alias:
            eb[t] = 2 if t in w16 else 1
            size[t] = C * H * (W + 2 * margin.get(t, 0)) * eb[t]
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
        m, b = margin.get(t, 0), eb[t]
        row = (W + 2 * m) * b
        loc[t] = (base + off[t] + m * b, C, H, W, b, row, H * row)
    # outermost first, so a Concat that feeds another has its slice before its own inputs are placed
    for n in reversed(nodes):
        if n.kind == 'concat':
            o, _, _, _, b, row, ch = loc[n.out]
            c0 = 0
            for i in n.ins:
                C, H, W = shp[i]
                loc[i] = (o + c0 * ch, C, H, W, b, row, ch)
                c0 += C
    for n in nodes:
        if n.kind == 'view':
            o, C, _, _, b, row, ch = loc[n.ins[0]]
            loc[n.out] = (o + n.ch0 * ch + n.r0 * row + n.c0 * b, n.nch, n.nr, n.nc, b, row * n.rs, ch)
    return loc


def stripes(need, HO, kh, kw, W, C, image, row=None):
    spans, o0 = [], 0
    while o0 < HO:
        o1 = HO
        while not rows_ok(kh, kw, need(o0, o1)[1] - need(o0, o1)[0], W, C, image, row):
            o1 -= 1
            assert o1 > o0, 'no stripe fits'
        spans.append((o0, o1))
        o0 = o1
    return spans


def emit(nodes, q, inp, shape, outs, image_input=True):
    """image_input: the input is uint8 pixels in image mode; else int8 (pixel - 128), as any other tensor."""
    """Returns (arena, tensor locations, shapes, layers, per-node stripe counts)."""
    A = Arena()
    shp = shapes(nodes, inp, shape)
    loc = place(nodes, shp, outs, A, inp)
    layers, counts, ident = [], [], {}
    view_of_input = set()
    for n in nodes:  # views, and views of views, of the input
        if n.kind == 'view' and (n.ins[0] == inp or n.ins[0] in view_of_input):
            view_of_input.add(n.out)
    for n in nodes:
        if n.kind in ('concat', 'view'):
            continue
        xo, C, H, W, xb, xrow, xch = loc[n.ins[0]]
        yo, CO, HO, WO, yb, yrow, ych = loc[n.out]
        image = n.ins[0] == inp and image_input
        # a view of the input (a whole recognizer's rows) is read as the
        # input's int8 bytes: only a signed input is that; in image mode the
        # engine would take the view for signed values the simulator does not
        assert not (image_input and n.ins[0] in view_of_input), \
            ('a view of an image-mode input', n.out)
        if n.kind == 'conv':
            qq = q[n.out]
            kh, kw = n.W.shape[2:]
            s, ph, pw = n.sh, n.ph, n.pw
            assert n.sh == n.sw, ('uneven stride left after lowering', n.out)
            assert kh == kw or ((kh, kw) in MEASURED and s == 1), \
                ('a kernel shape or stride not measured on the chip (HARDWARE.md)', n.out, (kh, kw), s)
            assert ph in (0, kh // 2) and pw in (0, kw // 2), ('the engine pads by half a kernel or not at all', n.out)
            wbits = qq.wq.size * 12
            assert wbits % 64 == 0, ('weight stream not a multiple of 64 bits', n.out)
            a_w = A.alloc(wbits // 8, pack12(qq.wq), share=True)
            a_bn = A.alloc(8 * CO, b''.join(struct.pack('<Q', w) for w in bnwords(qq)))

            def need(o0, o1, s=s, p=ph, k=kh):
                i0, i1 = o0 * s - p, (o1 - 1) * s - p + k
                return max(i0, 0), min(i1, H), i0 < 0, i1 > H
        elif n.kind == 'maxpool':
            # an identity 1x1 convolution feeding the pool on the out1 path
            kh = kw = 1
            if C not in ident:
                w = np.eye(C, dtype=np.int64).reshape(C, C, 1, 1)
                ident[C] = (A.alloc(C * C * 12 // 8, pack12(w)), A.alloc(8 * C, bytes(8 * C)))
            a_w, a_bn = ident[C]
            wbits = C * C * 12

            def need(o0, o1, n=n):
                i0, i1 = o0 * n.s - n.p, (o1 - 1) * n.s - n.p + n.k
                return max(i0, 0), min(i1, H), i0 < 0, i1 > H
        else:                                  # resize: nearest x2 in scale-up mode
            kh = kw = 1
            if ('bn', C) not in ident:
                ident[('bn', C)] = A.alloc(8 * max(C, 64), bytes(8 * max(C, 64)))
            a_bn = ident[('bn', C)]

            def need(o0, o1):
                return o0 // 2, (o1 + 1) // 2, False, False
        spans = stripes(need, HO, kh, kw, W, C, image, xrow // xb)
        if n.kind == 'resize':
            assert len(spans) == 1, ('resize needs stripes', n.out)
        for o0, o1 in spans:
            i0, i1, pt, pb = need(o0, o1)
            L = ll.Layer()
            # one row read: its row offset is never used, so the rows count as
            # packed and IN_IS_HSTRIPE (which sizes the pass by that offset) stays off
            rrow = W * xb if i1 - i0 == 1 else xrow
            packed = rrow == W * xb and xch == H * rrow and yrow == WO * yb and ych == HO * yrow
            L.set(WIDTH=W, HEIGHT=i1 - i0, CHANNEL=C, DRAM_OFSI0=rrow, DRAM_OFSI1=xch,
                  IN_ISIMAGE=int(image), IN_SIGNEDNESS=0 if image else 1,
                  # without it the engine takes the planes, read and written, as
                  # packed at the stripe's height (its channel offsets unused)
                  IN_IS_VSTRIPE=int(len(spans) > 1 or not packed),
                  # without it the engine steps rows by the width, not the row offset
                  IN_IS_HSTRIPE=int(rrow != W * xb))
            L.addr(0x010, xo + i0 * xrow)
            L.addr(0x034, a_bn)
            L.addr(0x038, a_bn)
            if n.kind == 'conv':
                L.addr(0x030, a_w)
                L.set(CONV_SETNUM=CO, CONV_KERSEL=KSEL[(kh, kw)], FCD_ENC_BIT_LENGTH=wbits, CONV_STRIDE={1: 0, 2: 1}[s],
                      CONV_LEFT_PAD=int(pw > 0), CONV_RIGHT_PAD=int(pw > 0), CONV_TOP_PAD=int(pt), CONV_BOTTOM_PAD=int(pb),
                      CNN_BNSCALE_EN=1, SCALE_SHIFT_ALPHA=qq.SA, SCALE_SHIFT_B=qq.SB, CONV_SHIFT_B=qq.CSB,
                      OUT0_BITDEPTH=int(yb == 2), DRAM_OFSO0=yrow, DRAM_OFSO1=ych)
                if qq.act and n.res and n.preact:
                    L.set(CNN_PREACT_EN=1, PRE_RELU_LEAKY_VAL=qq.act[0], PRE_RELU_LEAKY_SHIFT=qq.act[1])
                elif qq.act:
                    L.set(CNN_ACT_EN=1, RELU_LEAKY_VAL0=qq.act[0], RELU_LEAKY_SHIFT0=qq.act[1])
                if n.res:
                    ro, _, _, _, rb, erow, ech = loc[n.res]
                    L.addr(0x03c, ro + o0 * erow)
                    L.set(CNN_ELTWISE_EN=1, ELTWISE_COEFF1=qq.c1, ELTWISE_SHIFT1=qq.s1,
                          ELTWISE_INPUT_BIT_DEPTH=int(rb == 2), DRAM_OFSI2=erow, DRAM_OFSI3=ech)
                L.addr(0x044, yo + o0 * yrow)
            elif n.kind == 'maxpool':
                L.addr(0x030, a_w)
                L.set(CONV_SETNUM=C, CONV_KERSEL=4, FCD_ENC_BIT_LENGTH=wbits, OUT0_EN=0, OUT1_EN=1, OUT1_BITDEPTH=0,
                      CNN_POOL_EN=1, POOL_KERSIZE=POOL_K[n.k], POOL_STRIDE=n.s - 1, POOL_OUT_CAL_TYPE=1,
                      POOL_LEFT_PAD=int(n.p > 0), POOL_RIGHT_PAD=int(n.p > 0), POOL_TOP_PAD=int(pt), POOL_BOTTOM_PAD=int(pb),
                      DRAM_OFSO2=yrow, DRAM_OFSO3=ych)
                L.addr(0x048, yo + o0 * yrow)
            else:
                L.set(CNN_MODE=2, SCALE_UP_RATE=1, CNN_CONV_EN=0, OUT0_BITDEPTH=0, DRAM_OFSO0=yrow, DRAM_OFSO1=ych)
                L.addr(0x044, yo + o0 * yrow)
            layers.append(L)
        counts.append(len(spans))
    return A, loc, shp, layers, counts
