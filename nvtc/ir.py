"""ONNX (yolov8 LeakyReLU, head cut) -> hardware-shaped IR, plus a float executor.

Node kinds:
  conv    : x -> y, W (CO,CI,KH,KW), b, stride, pad, act ('leaky' slope|None),
            res (tensor name|None): y = res + act(conv(x)) when res is set (act before add)
  maxpool : k, s, p
  resize  : nearest x2
  concat  : inputs -> y (channel axis)
"""
import numpy as np, onnx
from onnx import numpy_helper

class Node:
    def __init__(self, kind, ins, out, **kw):
        self.kind, self.ins, self.out = kind, list(ins), out
        self.__dict__.update(kw)
    def __repr__(self):
        return f'{self.kind}({",".join(self.ins)} -> {self.out})'

def load(path, dw_chunk=None):
    """dw_chunk: (least channels, multiply-adds 3x3, multiply-adds 1x1): a
    depthwise convolution dearer than that as the engine's dense one runs as
    one dense convolution per slice of its channels (lower); None: never."""
    m = onnx.load(path)
    g = m.graph
    for i, n in enumerate(g.node):       # fused nodes are tracked by name: every node has one
        if not n.name:
            n.name = f'#{i}'
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    for n in g.node:
        if n.op_type == 'Constant':
            init[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
    users = {}
    for n in g.node:
        for i in n.input: users.setdefault(i, []).append(n)
    prod = {o: n for n in g.node for o in n.output}
    attr = lambda n: {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
    nodes, done = [], set()
    for n in g.node:
        if n.op_type == 'Constant' or n.name in done: continue
        a = attr(n)
        if n.op_type == 'Conv':
            assert set(a.get('dilations', [1, 1])) == {1}
            W = init[n.input[1]].astype(np.float64); b = init[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(W.shape[0])
            groups = a.get('group', 1)
            depthwise = groups > 1 and W.shape[:2] == (groups, 1)
            if groups > 1:
                # the engine has no grouped convolution: a group's weights go on
                # the diagonal of a dense one, zero elsewhere, which sums the same
                CO, CIG = W.shape[:2]; og = CO // groups
                D = np.zeros((CO, CIG * groups) + W.shape[2:])
                for gi in range(groups):
                    D[gi * og:(gi + 1) * og, gi * CIG:(gi + 1) * CIG] = W[gi * og:(gi + 1) * og]
                W = D
            st = a.get('strides', [1, 1]); pads = a.get('pads', [0, 0, 0, 0])
            assert pads[0] == pads[2] and pads[1] == pads[3], pads
            out, act, res, preact = n.output[0], None, None, True
            is_act = lambda m: m.op_type in ('LeakyRelu', 'Relu')
            slope = lambda m: attr(m).get('alpha', 0.0) if m.op_type == 'LeakyRelu' else 0.0
            u = users.get(out, [])
            if len(u) == 1 and is_act(u[0]):
                # conv, activation, then the residual add (YOLOv8's bottleneck)
                act = slope(u[0]); done.add(u[0].name); out = u[0].output[0]
                u2 = users.get(out, [])
                if len(u2) == 1 and u2[0].op_type == 'Add':
                    res = [i for i in u2[0].input if i != out][0]
                    done.add(u2[0].name); out = u2[0].output[0]
            elif len(u) == 1 and u[0].op_type == 'Add':
                # conv, the residual add, then the activation (ResNet's)
                res = [i for i in u[0].input if i != out][0]; preact = False
                done.add(u[0].name); out = u[0].output[0]
                u2 = users.get(out, [])
                if len(u2) == 1 and is_act(u2[0]):
                    act = slope(u2[0]); done.add(u2[0].name); out = u2[0].output[0]
            nodes.append(conv_node([n.input[0]] + ([res] if res else []), out, W, b, (st[0], st[1]), (pads[0], pads[1]),
                                   act, res, preact))
            nodes[-1].depthwise = depthwise
        elif n.op_type == 'AveragePool':
            # a mean over a column of kh rows (kernel (kh, 1), stride (kh, 1),
            # on kh rows): the engine pools square windows only, so a kh+1 x 1
            # depthwise convolution over the rows, its first tap 0, and the
            # row it centres the mean on
            k = a['kernel_shape']; s_ = a.get('strides', k)
            assert k[1] == 1 and s_ == k and not any(a.get('pads', [0] * 4)), a
            C = None
            nodes.append(Node('avgrows', [n.input[0]], n.output[0], k=k[0]))
        elif n.op_type == 'MaxPool':
            k = a['kernel_shape']; s = a.get('strides', [1, 1]); p = a.get('pads', [0, 0, 0, 0])
            assert k[0] == k[1] and s[0] == s[1] and len(set(p)) == 1
            nodes.append(Node('maxpool', [n.input[0]], n.output[0], k=k[0], s=s[0], p=p[0]))
        elif n.op_type == 'Resize':
            assert a.get('mode', b'nearest') in (b'nearest', 'nearest')
            sc = [x for x in n.input[1:] if x in init and init[x].size == 4]
            assert sc and list(init[sc[-1]][2:]) == [2.0, 2.0], [init.get(x) for x in n.input[1:]]
            nodes.append(Node('resize', [n.input[0]], n.output[0], f=2))
        elif n.op_type == 'Concat':
            assert a['axis'] == 1
            nodes.append(Node('concat', n.input, n.output[0]))
        elif n.op_type == 'Add':
            # a sum of two tensors no convolution of its own can take as its
            # residual (YuNet's neck: a backbone map, which a maxpool reads
            # too, plus the upsampled map below it): an identity 1x1
            # convolution over one, the other added by the engine's eltwise
            # path, as ResNet's add (before the activation; there is none)
            assert len(n.input) == 2 and not any(i in init for i in n.input), ('an Add of two tensors only', n.name)
            a_, b_ = n.input
            if prod.get(a_) is not None and prod[a_].op_type == 'Resize':
                a_, b_ = b_, a_
            # the eltwise path reads its input row for row at the output's
            # size, as signed bytes: no broadcast, and not the image input
            assert g.input[0].name not in (a_, b_), ('an Add of the image input', n.name)
            shp_ = shape_of(nodes, g.input[0].name, [d.dim_value for d in g.input[0].type.tensor_type.shape.dim])
            assert shp_[a_] == shp_[b_], ('an Add of two shapes (broadcast)', n.name, shp_[a_], shp_[b_])
            C = shp_[b_][0]
            nodes.append(conv_node([b_, a_], n.output[0], np.eye(C).reshape(C, C, 1, 1), np.zeros(C), (1, 1), (0, 0),
                                   None, a_, preact=False))
        elif n.op_type == 'Slice':
            # rows and columns of a tensor: a view of it, no work for the engine
            st_, en_, ax_ = (list(init[x]) for x in n.input[1:4])
            sp_ = list(init[n.input[4]]) if len(n.input) > 4 else [1] * len(ax_)
            v = dict(r0=0, rs=1, nr=None, c0=0, nc=None)
            for s0, e0, ax, sp in zip(st_, en_, ax_, sp_):
                if ax == 0:
                    assert s0 == 0 and sp == 1, ('slice over the batch', n.name)
                elif ax == 1:
                    assert sp == 1, ('channel step', n.name)
                    v.update(ch0=int(s0), nch=(int(e0), ))
                elif ax == 2:
                    v.update(r0=int(s0), rs=int(sp), nr=(int(e0), ))
                elif ax == 3:
                    assert sp == 1, ('column step', n.name)
                    v.update(c0=int(s0), nc=(int(e0), ))
            nodes.append(Node('view', [n.input[0]], n.output[0], **v))
        else:
            raise NotImplementedError(n.op_type)
    inp = g.input[0].name
    shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    outs = [o.name for o in g.output]
    lower(nodes, inp, shape, dw_chunk)
    pad_streams(nodes, outs)
    return nodes, inp, shape, outs


def pad_streams(nodes, outs):
    """The engine's weight stream must be a multiple of 64 bits (HARDWARE.md).
    A layer whose weights are not (YuNet's heads: a 3x3 over the one or ten
    maps of a 1x1 before it) reads more input channels, zero ones: the 1x1
    before it, its only reader, makes them with zero weights and bias, and
    this layer's weights for them are zero. The sums are the same. Layers
    that already fill whole words are not touched."""
    readers = {}
    for n in nodes:
        for i in n.ins:
            readers.setdefault(i, []).append(n)
    prod = {n.out: n for n in nodes}
    for n in nodes:
        if n.kind != 'conv' or n.W.size * 12 % 64 == 0:
            continue
        p = prod.get(n.ins[0])
        if p is None or p.kind != 'conv' or readers[p.out] != [n] or p.out in outs or p.res:
            # left as it is: emit refuses it, unless it never gets there (the
            # plate spotter's colour conversion, which compile.py drops)
            continue
        CO, CI = n.W.shape[:2]
        c = next((c for c in range(CI + 1, CI + 17) if CO * c * n.W.shape[2] * n.W.shape[3] * 12 % 64 == 0), None)
        assert c, ('no channel count makes whole 64-bit words', n.out)
        p.W = np.concatenate([p.W, np.zeros((c - CI,) + p.W.shape[1:])])
        p.b = np.concatenate([p.b, np.zeros(c - CI)])
        p.padded = c - CI
        n.W = np.concatenate([n.W, np.zeros((CO, c - CI) + n.W.shape[2:])], 1)
        assert p.W.size * 12 % 64 == 0, ('widened layer not a multiple of 64 bits', p.out)


def conv_node(ins, out, W, b, stride, pad, act, res, preact=True):
    """A convolution: W (CO, CI, KH, KW), per-axis stride (sh, sw) and pad
    (ph, pw); act a leaky slope (0: ReLU) or None; res a tensor added either
    after the activation (preact) or before it."""
    return Node('conv', ins, out, W=W, b=b, sh=stride[0], sw=stride[1], ph=pad[0], pw=pad[1],
                stride=stride[0] if stride[0] == stride[1] else None,
                pad=pad[0] if pad[0] == pad[1] else None, act=act, res=res, preact=preact)


def view_node(src, out, r0=0, rs=1, nr=None, c0=0, nc=None, ch0=0, nch=None):
    """Channels ch0 .. ch0 + nch, rows r0, r0 + rs, ... (nr of them) and
    columns c0 .. c0 + nc of src, columns outside it reading as zero."""
    return Node('view', [src], out, r0=r0, rs=rs, nr=nr, c0=c0, nc=nc, ch0=ch0, nch=nch)


def shape_of(nodes, inp, shape):
    """tensor -> (C, H, W), views resolved."""
    shp = {inp: tuple(shape[1:4])}
    for n in nodes:
        C, H, W = shp[n.ins[0]]
        if n.kind == 'conv':
            KH, KW = n.W.shape[2:]
            shp[n.out] = (n.W.shape[0], (H + 2 * n.ph - KH) // n.sh + 1, (W + 2 * n.pw - KW) // n.sw + 1)
        elif n.kind == 'maxpool':
            shp[n.out] = (C, (H + 2 * n.p - n.k) // n.s + 1, (W + 2 * n.p - n.k) // n.s + 1)
        elif n.kind == 'resize':
            shp[n.out] = (C, 2 * H, 2 * W)
        elif n.kind == 'concat':
            shp[n.out] = (sum(shp[i][0] for i in n.ins), H, W)
        elif n.kind == 'avgrows':
            shp[n.out] = (C, H // n.k, W)
        elif n.kind == 'view':
            if isinstance(n.nr, tuple):        # from a Slice: an end, not a count
                n.nr = len(range(n.r0, min(n.nr[0], H), n.rs))
            if isinstance(n.nc, tuple):
                n.nc = min(n.nc[0], W) - n.c0
            n.nr = len(range(n.r0, H, n.rs)) if n.nr is None else n.nr
            n.nc = W - n.c0 if n.nc is None else n.nc
            n.ch0 = getattr(n, 'ch0', 0)
            if isinstance(getattr(n, 'nch', None), tuple):
                n.nch = min(n.nch[0], C) - n.ch0
            n.nch = C - n.ch0 if getattr(n, 'nch', None) is None else n.nch
            shp[n.out] = (n.nch, n.nr, n.nc)
    return shp


IN_LIMIT = 129024   # bytes of input one pass may read (HARDWARE.md)
MAX_KW = 7          # the widest row kernel the engine has (1x7; square ones go to 11)
TALL_LIMIT = 65536  # bytes of input a pass of a k x 1 kernel reads at most (measured; 3x3 takes 129024)


def dense_macs(n, shp):
    """multiply-adds of a convolution as the engine runs it, dense"""
    C, H, W = shp[n.ins[0]]
    HO, WO = (H + 2 * n.ph - n.W.shape[2]) // n.sh + 1, (W + 2 * n.pw - n.W.shape[3]) // n.sw + 1
    return n.W.size * HO * WO


def lower(nodes, inp, shape, dw_chunk=None):
    """What the engine cannot run as ONNX has it, rewritten into what it can:
    - a convolution at an uneven stride (sh, sw): at stride 1, then a view
      that keeps every sh-th row;
    - a mean over 4 rows (avgrows): two 3 x 1 depthwise convolutions and a
      view of the row the mean lands on;
    - a 1 x KW convolution wider than the engine's widest (1 x 7): split in
      two, one over the columns left of each, one over those right, the
      second adding the first's result (its residual), on views of the input
      that reach into zero columns beside it (margins);
    - a depthwise convolution that, dense as the engine has it, would cost
      more multiply-adds than dw_chunk[1] (a 3x3) or dw_chunk[2] (a 1x1): one
      dense convolution per slice of its channels instead, the slices halved
      until each costs no more or is dw_chunk[0] channels, each on a view of
      its channels (and of its residual's), writing its slice of one buffer
      (a Concat). The sums are the same: the slices' weights off the
      diagonal were zeros;
    - a K x K convolution over a whole K x K map, K above 5 (a fully
      connected layer, as SFace's): K passes of a 1 x K kernel, one over each
      row (a view), each adding the last one's int16 sum (its residual).
    The engine reads a view's rows at its row offset only with IN_IS_HSTRIPE
    (emit.py)."""
    shp = shape_of(nodes, inp, shape)
    i = 0
    while i < len(nodes):
        n = nodes[i]
        if n.kind == 'conv' and getattr(n, 'depthwise', False) and dw_chunk and n.W.shape[0] > dw_chunk[0] \
                and dense_macs(n, shp) > dw_chunk[1 if n.W.shape[2] > 1 else 2]:
            C, k = n.W.shape[0], n.W.shape[0]
            while k > dw_chunk[0] and dense_macs(n, shp) * k / C > dw_chunk[1 if n.W.shape[2] > 1 else 2]:
                k //= 2
            assert C % k == 0 and k * k * n.W.shape[2] * n.W.shape[3] * 12 % 64 == 0, ('depthwise chunk', n.out, C, k)
            new, parts = [], []
            for g0 in range(0, C, k):
                v, o = f'{n.out}#in{g0}', f'{n.out}#{g0}'
                new.append(view_node(n.ins[0], v, ch0=g0, nch=k))
                res = None
                if n.res:
                    res = f'{n.out}#res{g0}'
                    new.append(view_node(n.res, res, ch0=g0, nch=k))
                c = conv_node([v] + ([res] if res else []), o, n.W[g0:g0 + k, g0:g0 + k], n.b[g0:g0 + k],
                              (n.sh, n.sw), (n.ph, n.pw), n.act, res, n.preact)
                new.append(c)
                parts.append(o)
            new.append(Node('concat', parts, n.out))
            nodes[i:i + 1] = new
            i += len(new) - 1
        elif (n.kind == 'conv' and n.W.shape[2] == n.W.shape[3] > 5 and shp[n.ins[0]][1:] == n.W.shape[2:]
              and n.ph == n.pw == 0 and n.sh == n.sw == 1):
            K = n.W.shape[2]
            assert K <= MAX_KW and not n.res, ('a whole-map kernel', n.out, K)
            new, chain = [], None
            for r in range(K):
                v, last = f'{n.out}#row{r}', r == K - 1
                new.append(view_node(n.ins[0], v, r0=r, nr=1))
                out = n.out if last else f'{n.out}#sum{r}'
                c = conv_node([v] + ([chain] if chain else []), out, n.W[:, :, r:r + 1, :],
                              n.b if last else np.zeros(n.W.shape[0]), (1, 1), (0, 0),
                              n.act if last else None, chain, preact=False)
                c.out16 = not last
                new.append(c)
                chain = out
            nodes[i:i + 1] = new
            i += len(new) - 1
        elif n.kind == 'conv' and n.sh != n.sw:
            assert n.sw == 1, ('a column stride', n.out)
            full = n.out + '#full'
            v = view_node(full, n.out, rs=n.sh)
            n.out, n.sh, n.stride = full, 1, 1
            nodes.insert(i + 1, v)
        elif n.kind == 'avgrows':
            # the mean of 4 rows, as two 3 x 1 passes: each row with the next
            # halved, then rows 0 and 2 of that halved, centred on row 1. One
            # 5 x 1 pass would be taller than the 4 rows it reads, which the
            # engine refuses ("Illegal input size", measured).
            C, H, W = shp[n.ins[0]]
            assert H == n.k == 4, ('a mean over a column of 4 rows only', n.out)
            def dw(taps, c):
                Wt = np.zeros((c, c, 3, 1))
                for k in range(c):
                    Wt[k, k, :, 0] = taps
                return Wt
            # a pass this tall reads at most 64 KB (measured): channels a group
            # at a time, each group's result a slice of one buffer (a Concat)
            cb = max(d for d in range(4, C + 1, 4) if C % d == 0 and d * 4 * W <= TALL_LIMIT)
            def passes(src, dst, taps, rows, pad):
                parts, new = [], []
                for g in range(0, C, cb):
                    v, o = f'{dst}#in{g}', f'{dst}#{g}'
                    new += [view_node(src, v, ch0=g, nch=cb, nr=rows),
                            conv_node([v], o, dw(taps, cb), np.zeros(cb), (1, 1), (pad, 0), None, None)]
                    parts.append(o)
                return new + [Node('concat', parts, dst)]
            # the second pass makes the one row it needs (rows 0..2 in, no
            # padding): its result is one row high, so it can be written
            # into a buffer with zero columns beside it (the row kernel's
            # margins), where only the channel offset counts
            p1 = n.out + '#pairs'
            new = passes(n.ins[0], p1, [0, 0.5, 0.5], 4, 1) + passes(p1, n.out, [0.5, 0, 0.5], 3, 0)
            nodes[i:i + 1] = new
            i += len(new) - 1
        elif n.kind == 'conv' and n.W.shape[2] == 1 and n.W.shape[3] > MAX_KW:
            KW = n.W.shape[3]; h = KW // 2
            assert n.pw == h and KW <= 2 * MAX_KW - 1 and n.sw == 1, ('row kernel', KW)
            assert not n.res, ('a split row kernel with its own residual', n.out)
            C, H, W = shp[n.ins[0]]
            CO = n.W.shape[0]
            # A: taps -h .. -h+6 over columns x-h .. x-h+6; B: taps -h+7 .. h
            WA = np.zeros(n.W.shape[:3] + (MAX_KW,)); WB = np.zeros_like(WA)
            WA[..., :MAX_KW] = n.W[..., :MAX_KW]
            WB[..., :KW - MAX_KW] = n.W[..., MAX_KW:]
            span = W + MAX_KW - 1
            m = max(h, KW - h)                 # the margins the views reach into
            # a pass reading through the margins counts 4 rows of each channel's
            # stride (measured): input channels a group at a time if need be,
            # each group's sum added to the last's in 16 bits
            row = W + 2 * m
            cb = C if C * 4 * row <= IN_LIMIT else max(
                d for d in range(4, C, 4) if C % d == 0 and d * 4 * row <= IN_LIMIT and CO * d * MAX_KW * 12 % 64 == 0)
            new, chain = [], None
            halves = [(-h, WA, np.zeros(CO), None), (-h + MAX_KW, WB, n.b, n.act)]
            for k, (c0, Wt, b, act) in enumerate(halves):
                vin = f'{n.out}#{"ab"[k]}_in'
                new.append(view_node(n.ins[0], vin, c0=c0, nc=span))
                for g in range(0, C, cb):
                    last = k == 1 and g + cb == C
                    src = vin
                    if cb < C:
                        src = f'{vin}{g}'
                        new.append(view_node(vin, src, ch0=g, nch=cb))
                    out = n.out if last else f'{n.out}#{"ab"[k]}{g}'
                    c = conv_node([src] + ([chain] if chain else []), out, Wt[:, g:g + cb], b if last else np.zeros(CO),
                                  (1, 1), (n.ph, 0), act if last else None, chain, preact=False)
                    c.out16 = not last
                    new.append(c)
                    chain = out
            nodes[i:i + 1] = new
            i += len(new) - 1
        i += 1
        shp = shape_of(nodes, inp, shape)

def wide(nodes, outs):
    """The tensors kept in 16 bits: the outputs, and a split layer's partial sums."""
    return set(outs) | {n.out for n in nodes if n.kind == 'conv' and getattr(n, 'out16', False)}


def conv_taps(xp, W, sh, sw, H, Wd):
    """A convolution over a padded input, tap by tap. A depthwise one (W
    nonzero on its diagonal only, as ir.load expands them) channel by
    channel: the same sums without the zeros."""
    CO, CI, KH, KW = W.shape
    diag = None
    if CO == CI:
        d = W[np.arange(CO), np.arange(CO)]                  # (C, KH, KW)
        if not np.any(W) or np.count_nonzero(W) == np.count_nonzero(d):
            diag = d
    out = np.zeros((CO, H * Wd))
    for ky in range(KH):
        for kx in range(KW):
            x = xp[:, ky:ky + sh * H:sh, kx:kx + sw * Wd:sw].reshape(CI, -1)
            out += diag[:, ky, kx][:, None] * x if diag is not None else W[:, :, ky, kx] @ x
    return out.reshape(CO, H, Wd)


def conv_f(x, W, sh, sw, ph, pw):
    KH, KW = W.shape[2:]
    xp = np.pad(x, ((0, 0), (ph, ph), (pw, pw)))
    H = (xp.shape[1] - KH) // sh + 1; Wd = (xp.shape[2] - KW) // sw + 1
    return conv_taps(xp, W, sh, sw, H, Wd)


def window(x, n):
    """A view's channels, rows and columns of x, columns outside it zero."""
    m = max(0, -n.c0, n.c0 + n.nc - x.shape[2])
    xp = np.pad(x[n.ch0:n.ch0 + n.nch], ((0, 0), (0, 0), (m, m)))
    return xp[:, n.r0:n.r0 + n.rs * n.nr:n.rs, n.c0 + m:n.c0 + m + n.nc]

def maxpool_f(x, k, s, p):
    xp = np.pad(x, ((0, 0), (p, p), (p, p)), constant_values=-np.inf)
    H = (xp.shape[1] - k) // s + 1; W = (xp.shape[2] - k) // s + 1
    out = np.full((x.shape[0], H, W), -np.inf)
    for ky in range(k):
        for kx in range(k):
            out = np.maximum(out, xp[:, ky:ky + s * H:s, kx:kx + s * W:s])
    return out

def run_float(nodes, inp, x):
    t = {inp: x}
    for n in nodes:
        if n.kind == 'conv':
            y = conv_f(t[n.ins[0]], n.W, n.sh, n.sw, n.ph, n.pw) + n.b[:, None, None]
            if n.res and not n.preact: y = y + t[n.res]
            if n.act is not None: y = np.where(y >= 0, y, y * n.act)
            if n.res and n.preact: y = y + t[n.res]
        elif n.kind == 'view': y = window(t[n.ins[0]], n)
        elif n.kind == 'maxpool': y = maxpool_f(t[n.ins[0]], n.k, n.s, n.p)
        elif n.kind == 'resize': y = t[n.ins[0]].repeat(2, 1).repeat(2, 2)
        elif n.kind == 'concat': y = np.concatenate([t[i] for i in n.ins], 0)
        t[n.out] = y
    return t


# BT.601 full range, RGB 0..255 -> (Y, U, V) - 128 over 128: what SigmaStar's
# colour conversion in front of a network computes (its weights and bias)
YUV601_W = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]]) / 128
YUV601_B = np.array([-1.0, 0.0, 0.0])


def drop_input_yuv(nodes, inp):
    """A leading 1x1 convolution that turns RGB pixels into BT.601 (YUV - 128)
    / 128 removed: the network takes the camera's own Y, U and V (as int8,
    less 128) instead, and its padding is a zero of YUV as it was trained.
    Refused unless the weights are that conversion."""
    first = [n for n in nodes if inp in n.ins]
    assert len(first) == 1, 'one layer on the input'
    a = first[0]
    assert a.kind == 'conv' and a.W.shape[:2] == (3, 3) and a.W.shape[2:] == (1, 1) and a.act is None and not a.res
    err = max(np.abs(a.W[:, :, 0, 0] - YUV601_W).max() * 128, np.abs(a.b - YUV601_B).max())
    assert err < 0.01, ('the input layer is not a BT.601 conversion', err)
    for n in nodes:
        n.ins = [inp if i == a.out else i for i in n.ins]
        if getattr(n, 'res', None) == a.out:
            n.res = inp
    nodes.remove(a)
    return err
