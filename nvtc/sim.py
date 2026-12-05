"""Bit-exact integer executor of the lowered network (NT9856x CNN arithmetic, round half away)."""
import numpy as np
from . import ir

def away(v, s):
    v = np.asarray(v, np.int64)
    if s <= 0: return v << (-s)
    return np.sign(v) * ((np.abs(v) + (1 << (s - 1))) >> s)

def conv_i(x, w, sh, sw, ph, pw):
    # in float64, for BLAS: every product and partial sum is a whole number
    # well under 2^53 (int8 or int16 activations, 12-bit weights), so exact
    CO, CI, KH, KW = w.shape
    assert CI * KH * KW * (1 << 15) * (1 << 11) < (1 << 53)
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw))).astype(np.float64)
    wf = w.astype(np.float64)
    H = (xp.shape[1] - KH) // sh + 1; W = (xp.shape[2] - KW) // sw + 1
    return np.rint(ir.conv_taps(xp, wf, sh, sw, H, W)).astype(np.int64)

def leaky(v, act):
    val, sh = act
    return np.where(v >= 0, v, away(v * val, sh + 7))

def conv_layer(q, x, e=None):
    n = q.n
    acc = conv_i(x, q.wq, n.sh, n.sw, n.ph, n.pw)
    v = acc + (q.cb[:, None, None] << q.CSB)
    pre = n.res and n.preact and q.act
    if pre: v = leaky(v, q.act)                        # pre-activation: after conv bias, before alpha
    v = away(v * q.alpha[:, None, None], q.SA) + (q.bnb[:, None, None] << q.SB)
    if n.res:
        v = v + away(e.astype(np.int64) * q.c1, q.s1)
    v = np.clip(v, -32768, 32767)
    if not pre and q.act: v = leaky(v, q.act)          # after the residual add, or with none
    if q.out16: return np.clip(v, -32768, 32767)
    return np.clip(away(v, 8), -128, 127)

def run(nodes, q, inp, xq):
    t = {inp: xq.astype(np.int64)}
    for n in nodes:
        if n.kind == 'conv': y = conv_layer(q[n.out], t[n.ins[0]], t[n.res] if n.res else None)
        elif n.kind == 'maxpool':
            xp = np.pad(t[n.ins[0]], ((0, 0), (n.p, n.p), (n.p, n.p)), constant_values=-(1 << 40))
            H = (xp.shape[1] - n.k) // n.s + 1; W = (xp.shape[2] - n.k) // n.s + 1
            y = np.full((xp.shape[0], H, W), -(1 << 40), np.int64)
            for ky in range(n.k):
                for kx in range(n.k): y = np.maximum(y, xp[:, ky:ky + n.s * H:n.s, kx:kx + n.s * W:n.s])
        elif n.kind == 'resize': y = t[n.ins[0]].repeat(2, 1).repeat(2, 2)
        elif n.kind == 'concat': y = np.concatenate([t[i] for i in n.ins], 0)
        elif n.kind == 'view': y = ir.window(t[n.ins[0]], n)
        t[n.out] = y
    return t
