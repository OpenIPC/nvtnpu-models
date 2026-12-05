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

def load(path):
    m = onnx.load(path)
    g = m.graph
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
            if groups > 1:
                # the engine has no grouped convolution: a group's weights go on
                # the diagonal of a dense one, zero elsewhere, which sums the same
                CO, CIG = W.shape[:2]; og = CO // groups
                D = np.zeros((CO, CIG * groups) + W.shape[2:])
                for gi in range(groups):
                    D[gi * og:(gi + 1) * og, gi * CIG:(gi + 1) * CIG] = W[gi * og:(gi + 1) * og]
                W = D
            ks = W.shape[2:]; st = a.get('strides', [1, 1]); pads = a.get('pads', [0, 0, 0, 0])
            assert st[0] == st[1] and len(set(pads)) == 1, (st, pads)
            out, act, res = n.output[0], None, None
            u = users.get(out, [])
            if len(u) == 1 and u[0].op_type in ('LeakyRelu', 'Relu'):
                act = attr(u[0]).get('alpha', 0.0) if u[0].op_type == 'LeakyRelu' else 0.0
                done.add(u[0].name); out = u[0].output[0]
                u2 = users.get(out, [])
                if len(u2) == 1 and u2[0].op_type == 'Add':
                    other = [i for i in u2[0].input if i != out][0]
                    res = other; done.add(u2[0].name); out = u2[0].output[0]
            nodes.append(Node('conv', [n.input[0]] + ([res] if res else []), out, W=W, b=b, stride=st[0], pad=pads[0], act=act, res=res,
                              groups=groups))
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
        else:
            raise NotImplementedError(n.op_type)
    inp = g.input[0].name
    shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    outs = [o.name for o in g.output]
    return nodes, inp, shape, outs

def conv_f(x, W, stride, pad):
    CO, CI, KH, KW = W.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    H = (xp.shape[1] - KH) // stride + 1; Wd = (xp.shape[2] - KW) // stride + 1
    out = np.zeros((CO, H, Wd))
    for ky in range(KH):
        for kx in range(KW):
            out += np.einsum('oi,ihw->ohw', W[:, :, ky, kx], xp[:, ky:ky + stride * H:stride, kx:kx + stride * Wd:stride], optimize=True)
    return out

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
            y = conv_f(t[n.ins[0]], n.W, n.stride, n.pad) + n.b[:, None, None]
            if n.act is not None: y = np.where(y >= 0, y, y * n.act)
            if n.res: y = y + t[n.res]
        elif n.kind == 'maxpool': y = maxpool_f(t[n.ins[0]], n.k, n.s, n.p)
        elif n.kind == 'resize': y = t[n.ins[0]].repeat(2, 1).repeat(2, 2)
        elif n.kind == 'concat': y = np.concatenate([t[i] for i in n.ins], 0)
        t[n.out] = y
    return t


def fold_input_linear(nodes, inp):
    """A 1x1 convolution on the input with no activation (a colour conversion,
    as SigmaStar's tools put in front of a network) folded into the
    convolution that takes it: the engine cannot run it on its own (its 9
    weights are not a whole 64-bit weight stream). Exact away from the
    picture's edge; in the padding, a zero is now a zero pixel and not a
    zero of the converted one."""
    first = [n for n in nodes if inp in n.ins]
    if len(first) != 1:
        return False
    a = first[0]
    if not (a.kind == 'conv' and a.W.shape[2:] == (1, 1) and a.stride == 1 and a.pad == 0 and a.act is None and not a.res):
        return False
    users = [n for n in nodes if a.out in n.ins]
    if len(users) != 1 or users[0].kind != 'conv' or users[0].res:
        return False
    b = users[0]
    W1 = a.W[:, :, 0, 0]                                     # (mid, in)
    b.b = b.b + np.einsum('omyx,m->o', b.W, a.b)
    b.W = np.einsum('omyx,mi->oiyx', b.W, W1)
    b.ins = [inp if i == a.out else i for i in b.ins]
    nodes.remove(a)
    return True


def scale_input(nodes, inp, k):
    """The network takes pixels times k (255 for one trained on 0..255): its
    first convolutions' weights times k, so it takes nvtc's 0..1."""
    for n in nodes:
        if inp in n.ins:
            assert n.kind == 'conv', n.kind
            n.W = n.W * k
