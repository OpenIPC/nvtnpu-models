"""Calibration, scale groups and integer parameters for the NT9856x CNN.

Activations: int8 symmetric per tensor (input image uint8, scale 1/255); head outputs int16.
Weights: 12-bit symmetric per output channel. Requant through the BN word:
v = away(acc * alpha >> SA) + (bnb << SB), v in units u = so/256 (int8 out) or so (int16 out).
"""
import numpy as np
from . import ir

LEAKY = (819, 6)          # 819 / 2^(6+7) = 0.09998
RELU = (0, 0)             # slope 0

class UF:
    def __init__(self): self.p = {}
    def f(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a: self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def u(self, a, b): self.p[self.f(a)] = self.f(b)

def calibrate(nodes, inp, images):
    amax = {}
    for x in images:
        t = ir.run_float(nodes, inp, x)
        for k, v in t.items(): amax[k] = max(amax.get(k, 0.0), float(np.abs(v).max()))
    return amax

def scales(nodes, inp, outs, amax, in_scale=1.0 / 255):
    """in_scale: 1/255 for an image (uint8 pixels as 0..1), 1/128 for a signed input (pixel - 128 as -1..1)."""
    uf = UF()
    for n in nodes:
        if n.kind == 'concat':
            for i in n.ins: uf.u(i, n.out)
        elif n.kind in ('maxpool', 'resize', 'view'):
            uf.u(n.ins[0], n.out)
    grp = {}
    for k, v in amax.items():
        r = uf.f(k); grp[r] = max(grp.get(r, 0.0), v)
    s = {}
    w16 = ir.wide(nodes, outs)
    # a view of the input (a whole recognizer's rows) is the input's bytes: its
    # scale; nothing else may share the input's group (a concat with it would
    # rescale the input)
    for k in amax:
        if k == inp or uf.f(k) == uf.f(inp): s[k] = in_scale
        elif k in w16: s[k] = amax[k] * 1.02 / 32767
        else: s[k] = grp[uf.f(k)] / 127.0
    assert all(n.kind == 'view' for n in nodes if uf.f(n.out) == uf.f(inp)), 'input tied to a group'
    for o in outs: assert all(uf.f(o) != uf.f(k) or k == o for k in amax), o
    return s

def fit_shift(maxval, lim, smax=31):
    """largest shift s in [0, smax] with maxval * 2^s <= lim"""
    s = 0
    while s < smax and maxval * 2 ** (s + 1) <= lim: s += 1
    return s

class QConv:
    pass

def qconv(n, s, outs):
    q = QConv(); q.n = n
    sx, so = s[n.ins[0]], s[n.out]
    q.out16 = n.out in outs or getattr(n, 'out16', False)
    u = so if q.out16 else so / 256
    W = n.W; CO = W.shape[0]
    sw = np.abs(W).reshape(CO, -1).max(1) / 2047; sw[sw == 0] = 1
    q.wq = np.clip(np.round(W / sw[:, None, None, None]), -2047, 2047).astype(np.int64)
    M = sx * sw / u
    # the zero channels ir.pad_streams added compute 0 whatever their alpha:
    # 0, so they do not set the shift the others get (other all-zero
    # channels keep theirs, so the models built before stay the same bytes)
    M[CO - getattr(n, 'padded', 0):] = 0
    q.SA = fit_shift(float(M.max()), 2 ** 23 - 1)
    q.alpha = np.round(M * 2 ** q.SA).astype(np.int64)
    q.SB = q.CSB = 0
    q.bnb = np.zeros(CO, np.int64); q.cb = np.zeros(CO, np.int64)
    if n.res and n.preact:
        # pre-activation runs on acc + conv-bias, before alpha: bias goes in accumulator units
        B = n.b / (sx * sw)
        while np.abs(B).max() / 2 ** q.CSB > 2047: q.CSB += 1
        assert q.CSB <= 20, ('conv bias shift', n.out, q.CSB)
        q.cb = np.round(B / 2 ** q.CSB).astype(np.int64)
    else:
        B = n.b / u
        while np.abs(B).max() / 2 ** q.SB > 2047: q.SB += 1
        assert q.SB <= 20, ('bias shift', n.out, q.SB)
        q.bnb = np.round(B / 2 ** q.SB).astype(np.int64)
    # LeakyReLU 0.1 or ReLU: the engine's leaky slope is val / 2^(shift+7)
    if n.act is None:
        q.act = None
    elif abs(n.act - 0.1) < 1e-6:
        q.act = LEAKY
    else:
        assert n.act == 0.0, n.act
        q.act = RELU
    if n.res:
        K = s[n.res] / u
        q.s1 = fit_shift(K, 32767)
        q.c1 = int(round(K * 2 ** q.s1))
    return q

def bnwords(q):
    w = []
    for a, b, c in zip(q.alpha, q.bnb, q.cb):
        assert -2 ** 23 <= a < 2 ** 23 and -2048 <= b < 2048 and -2048 <= c < 2048
        w.append((int(a) & 0xffffff) | ((int(b) & 0xfff) << 36) | ((int(c) & 0xfff) << 48))
    return w
