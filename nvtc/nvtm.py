"""The .nvtm model file (FORMAT.md): everything a loader needs to run a compiled
network on the NT9856x CNN engine, with no knowledge of the network itself.

    header      magic "NVTM", version, arena size, program offset and size,
                counts of tensors, blobs and relocations
    tensors     name, arena offset, C, H, W, bytes per element, flags, scale
    blobs       (arena offset, size, bytes): weights, BN words, the program
    relocs      u32 arena offsets of commands to relocate (see ll.py)

All integers are little-endian.
"""
import struct

MAGIC = b'NVTM'
VERSION = 1
HEADER = struct.Struct('<4s7I')            # magic, version, arena, prog_off, prog_size, n_tensors, n_blobs, n_relocs
TENSOR = struct.Struct('<32sIHHHBBf')      # name, offset, C, H, W, bytes, flags, scale
# flags: network input; signed elements (an input: int8 pixel - 128); planar
# RGB uint8 image input; with T_SIGNED on an input, its planes are Y, U, V
T_INPUT, T_SIGNED, T_IMAGE, T_YUV = 1, 2, 4, 8


def write(path, arena_size, prog_off, prog, blobs, relocs, tensors):
    """tensors: [(name, offset, C, H, W, bytes, flags, scale)]"""
    out = bytearray(HEADER.pack(MAGIC, VERSION, arena_size, prog_off, len(prog), len(tensors), len(blobs) + 1, len(relocs)))
    for name, off, C, H, W, b, flags, scale in tensors:
        out += TENSOR.pack(name.encode()[:31], off, C, H, W, b, flags, scale)
    for off, data in list(blobs) + [(prog_off, prog)]:
        out += struct.pack('<2I', off, len(data)) + data + bytes(-len(data) % 4)
    out += struct.pack('<%dI' % len(relocs), *relocs)
    open(path, 'wb').write(out)


def read(path):
    d = open(path, 'rb').read()
    magic, ver, arena, prog_off, prog_size, nt, nb, nr = HEADER.unpack_from(d, 0)
    assert magic == MAGIC and ver == VERSION, (magic, ver)
    p = HEADER.size
    tensors = []
    for _ in range(nt):
        name, *rest = TENSOR.unpack_from(d, p)
        tensors.append((name.rstrip(b'\0').decode(), *rest))
        p += TENSOR.size
    blobs = []
    for _ in range(nb):
        off, n = struct.unpack_from('<2I', d, p)
        blobs.append((off, d[p + 8:p + 8 + n]))
        p += 8 + n + (-n % 4)
    relocs = list(struct.unpack_from('<%dI' % nr, d, p))
    return dict(arena=arena, prog_off=prog_off, prog_size=prog_size, tensors=tensors, blobs=blobs, relocs=relocs)


def image(m, base_pa=0):
    """The arena as a loader builds it, relocated for an arena at physical base_pa."""
    from .ll import RELOC_NEXT
    a = bytearray(m['arena'])
    for off, data in m['blobs']:
        a[off:off + len(data)] = data
    for r in m['relocs']:
        if r & RELOC_NEXT:
            o = r & ~RELOC_NEXT
            v = struct.unpack_from('<Q', a, o)[0] + (base_pa << 8)
            struct.pack_into('<Q', a, o, v & (2 ** 64 - 1))
        else:
            v = struct.unpack_from('<I', a, r)[0] + base_pa
            struct.pack_into('<I', a, r, v & 0xffffffff)
    return a
