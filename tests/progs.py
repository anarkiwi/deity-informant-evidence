"""Test programs: a tiny two-pass assembler over jennings (``label:``, ``.byte``, ``.org`` and
``{expr}``) and the I/O span they use.

Operands may hold ``{expr}`` over labels and the ``lo``/``hi`` helpers; a bare symbolic operand
is wrapped automatically. Returns the full memory image and the label table.
"""

from __future__ import annotations

from deity_informant_6502.vm import PcodeMPU as MPU
from jennings.assembler import Assembler

__all__ = ["IO", "assemble", "assemble_end", "lo", "hi"]

#: The I/O page the test programs store to.
IO = (0xC000, 0xC100)

_ASM = Assembler(MPU())


def lo(v):
    return v & 0xFF


def hi(v):
    return v >> 8 & 0xFF


def _wrapped(ln):
    """An instruction with a bare symbolic operand in braces."""
    mnemonic, _, operand = ln.partition(" ")
    operand = operand.lstrip()
    mark = operand[:1] if operand[:1] in ("#", "(") else ""
    body = operand[len(mark) :]
    ends = [] if mark == "#" else [i for i in map(body.find, ",)") if i >= 0]
    end = min(ends, default=len(body))
    if not end or body[0] in "${" or body[:end] == "A":
        return ln
    return f"{mnemonic} {mark}{{{body[:end]}}}{body[end:]}"


def _evaluated(ln, labels):
    """An instruction with each ``{expr}`` as hexadecimal, a placeholder without ``labels``."""
    out, *fields = ln.split("{")
    for field in fields:
        expr, _, tail = field.partition("}")
        v = 0x1234
        if labels is not None:
            v = eval(expr, {"lo": lo, "hi": hi}, labels)  # pylint: disable=eval-used
        out += (f"${v & 0xFF:02X}" if out.endswith("#") else f"${v:04X}") + tail
    return out


def assemble(src, org=0x1000):
    """Two-pass assembly of ``src``; the image and the label table."""
    lines = [ln.split(";")[0].strip() for ln in src.strip().splitlines()]
    labels = {}
    img = bytearray(0x10000)
    for final in (False, True):
        img = bytearray(0x10000)
        pc = org
        for ln in lines:
            label, colon, rest = ln.partition(":")
            if colon and label.isidentifier():
                labels[label] = pc
                ln = rest.lstrip()
            if not ln:
                continue

            if ln.startswith(".org"):
                pc = int(ln.split()[1].lstrip("$"), 16)
                continue
            if ln.startswith(".byte"):
                ns = {"lo": lo, "hi": hi}
                vals = [
                    (
                        eval(x.replace("$", "0x"), ns, labels)  # pylint: disable=eval-used
                        if final
                        else 0
                    )
                    for x in ln[5:].split(",")
                ]
                img[pc : pc + len(vals)] = bytes(v & 0xFF for v in vals)
                pc += len(vals)
                continue
            b = _ASM.assemble(_evaluated(_wrapped(ln), labels if final else None), pc)
            img[pc : pc + len(b)] = bytes(b)
            pc += len(b)
    return img, labels


def assemble_end(src, org=0x1000, patch=None):
    """``(image, labels, loaded range)`` of ``src`` at ``org``, ``patch`` bytes at labels."""
    img, labels = assemble(src, org)
    for label, data in (patch or {}).items():
        img[labels[label] : labels[label] + len(data)] = bytes(data)
    return img, labels, (org, labels["end"])
