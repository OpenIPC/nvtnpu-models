"""Linked-list (LL) programs for the NT9856x CNN engine.

A program is a sequence of 64-bit commands the engine fetches itself:

    update   (8 << 60) | (byte_enable << 44) | (register << 32) | value
    next     (2 << 60) | (address << 8) | table      jump to the next layer's block
    null     table                                   end of the program

One Layer is one block: every register of regs.REGS, then a jump to the next
block (or null after the last). Address registers hold arena offsets when the
program is built; relocations turn them into physical addresses at load time:

    RELOC_WORD  the low 32 bits of the command += arena physical address
    RELOC_NEXT  the whole command += arena physical address << 8
"""
import struct

from .regs import REGS, FIELD

ADDR_REGS = {0x010, 0x030, 0x034, 0x038, 0x03c, 0x040, 0x044, 0x048}
RELOC_NEXT = 0x80000000

DEFAULTS = dict(
    BATCH_NUM=1, CNN_CONV_EN=1, OUT0_EN=1, OUT0_BITDEPTH=1, OUT1_BITDEPTH=1,
    IN_SIGNEDNESS=1, OUT0_SIGNEDNESS=1, OUT1_SIGNEDNESS=1, POOLING_SIGNEDNESS=1,
    ELTWISE_INPUT_SIGN=1, ELTWISE_COEFF0=1,
    IN_SCALE=1, CONV_OUT_SCALE=1, ELTWISE_OUT_SCALE=1, OUT0_SCALE=1, ACT_OUT1_SCALE=1, POOL_OUT_SCALE=1,
)


class Layer:
    def __init__(self):
        self.val = {o: 0 for o, _, _ in REGS}
        self.reloc = set()
        for k, v in DEFAULTS.items():
            self.field(k, v)

    def field(self, name, v):
        o, hi, lo = FIELD[name]
        assert 0 <= v < 1 << (hi - lo + 1), ('value does not fit the field', name, v)
        m = ((1 << (hi - lo + 1)) - 1) << lo
        self.val[o] = (self.val[o] & ~m) | ((v << lo) & m)

    def get(self, name):
        o, hi, lo = FIELD[name]
        return (self.val[o] >> lo) & ((1 << (hi - lo + 1)) - 1)

    def addr(self, reg, arena_offset):
        """An address register: an arena offset now, a physical address once relocated."""
        assert reg in ADDR_REGS
        self.val[reg] = arena_offset & 0xffffffff
        self.reloc.add(reg)

    def set(self, **fields):
        for k, v in fields.items():
            self.field(k, v)


def chain(layers, base):
    """Encode layers as one program to be placed at arena offset `base`.

    Returns (program bytes, relocations as arena offsets of the commands, each
    or-ed with RELOC_NEXT for a jump)."""
    # The table index is 8 bits: past 255 it would run into the jump address. What the
    # engine does with it beyond telling blocks apart has not been measured, so stay in range.
    assert len(layers) <= 255, ('more than 255 blocks in one program', len(layers))
    size = (len(REGS) + 1) * 8
    out, rel = bytearray(), []
    for i, L in enumerate(layers):
        for o, _, _ in REGS:
            if o in L.reloc:
                rel.append(base + len(out))
            out += struct.pack('<Q', (1 << 63) | (0xf << 44) | (o << 32) | L.val[o])
        if i + 1 < len(layers):
            rel.append(RELOC_NEXT | (base + len(out)))
            out += struct.pack('<Q', (2 << 60) | ((base + (i + 1) * size) << 8) | (i + 1))
        else:
            out += struct.pack('<Q', i + 1)
    return bytes(out), rel
