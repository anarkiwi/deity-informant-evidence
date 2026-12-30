# pylint: disable=too-many-lines
"""The facts of a repeatedly called entry's calls, whatever proved them: the :class:`Facts`
type, its join, union and diff, exactness records, the refusals, and the tables the native
runs note fetches and slots by with the decoding of what they note (docs/facts.md).
"""

import numpy as np
from deity_informant_analysis.flow.graph import LEN, instruction_bytes
from deity_informant_6502.isa import OPCODES, length

from deity_informant_evidence import components as C
from deity_informant_evidence.layout import INDEXES, N_ACC, bitsets, flat

from deity_informant_evidence.core import proof
from deity_informant_evidence.core.proof import (
    Facts,
    Unproven,
    Reads,
    LIMIT,
    MAX_CYCLES,
    merge,
    per_state,
    kept_scratch,
    BY_DETERMINISM,
    BY_TAINT,
    EXACT_BY,
    exactness,
    MAPPED,
    KINDS,
    keyed,
    elements,
    diff,
    union,
    VALUE_FIELDS,
)

__all__ = [
    "Facts",
    "Unproven",
    "Reads",
    "LIMIT",
    "MAX_CYCLES",
    "merge",
    "per_state",
    "kept_scratch",
    "BY_DETERMINISM",
    "BY_TAINT",
    "EXACT_BY",
    "exactness",
    "MAPPED",
    "KINDS",
    "keyed",
    "elements",
    "diff",
    "union",
    "VALUE_FIELDS",
    "joined",
    "exclude",
    "song_data",
    "footprint",
    "ADDRESSING",
    "WRAP",
    "POINTS_X",
    "SLOT_TABLES",
    "FETCH_TABLES",
    "address_of",
    "pair_of",
    "decoded",
    "differ",
    "stored_sets",
]


def joined(parts, images=None, apart=False):
    """Join run facts, consulting the decoder for image-dependent byte coverage."""
    return proof.joined(parts, images, apart, footprint=footprint)


def exclude(volatile):
    """The ranges a certificate takes to carry no state: the stack page and `volatile`."""
    return ((C.STACK.start, C.STACK.stop), *volatile)


def song_data(facts, image):
    """bool [65536]: the bytes the loads of `facts` read, minus those its stores may write,
    minus the bytes of its instructions (:func:`footprint`'s ``code``)."""
    loaded, stored, code = footprint(facts, image)
    return loaded & ~stored & ~code


def footprint(facts, image):
    """bool [65536] ``(loaded, stored, code)``: the bytes the loads and stores of `facts`
    take and those of its instructions, each executed instruction in every form its opcode
    takes: each opcode the ``fetches`` of `facts` hold at it, where it has them, and the one
    `image` holds."""
    loaded, stored, ran = (np.zeros(0x10000, bool) for _ in range(3))
    for (_, store), at in facts.accesses.items():
        (stored if store else loaded)[list(at)] = True
    ran[list(facts.executed)] = True
    code = instruction_bytes(np.frombuffer(flat(image), np.uint8), ran)
    fetched = getattr(facts, "fetches", None) or {}
    for pc in facts.executed & fetched.keys():
        for op in fetched[pc]:
            code[[(pc + i) & 0xFFFF for i in range(length(op))]] = True
    return loaded, stored, code


#: Opcodes whose operand bytes form an address or a control transfer.
ADDRESSING = np.array([OPCODES[op][1] not in ("imm", "impl", "acc") for op in range(256)])


#: Index masks by opcode: zero-page indexed modes wrap in the page.
WRAP = np.array([0xFF if OPCODES[op][1] in ("zpx", "zpy") else 0xFFFF for op in range(256)])
#: Opcodes of the ``(zp,X)`` mode: their pair is the pointer's address and the pointer.
POINTS_X = np.array([OPCODES[op][1] == "indx" for op in range(256)])


#: The per-opcode tables :meth:`~deity_informant_evidence.native.MPU.slot_calls` places
#: accesses by.
SLOT_TABLES = (
    N_ACC.astype(np.uint8).tobytes(),
    INDEXES.astype(np.uint8).tobytes(),
    WRAP.tolist(),
    POINTS_X.astype(np.uint8).tobytes(),
)


def address_of(k):
    """The address of a slot key."""
    return int(k & 0xFFFF)


def pair_of(k):
    """``(base, index)`` of a pair key."""
    return int(k >> 16 & 0xFFFF), int(k & 0xFFFF)


def decoded(keys, bad, value):
    """``{(pc, store, i): frozenset of value(key)}`` of encoded keys, `bad` instructions
    left out."""
    out = {}
    for k in np.unique(np.concatenate(keys)) if keys else ():
        q = (int(k >> 36), bool(k >> 35 & 1), int(k >> 32 & 7))
        if q[0] not in bad:
            out.setdefault(q, set()).add(value(k))
    return {q: frozenset(v) for q, v in sorted(out.items())}


def differ(got, known, bad):
    """The instructions but `bad` whose slots `got` do not join to their accesses `known`
    (``{(pc, store): addresses}``)."""
    seen = {}
    for (q, st, _), at in got.items():
        seen[(q, st)] = seen.get((q, st), frozenset()) | at
    return {q for (q, st), at in known.items() if q not in bad and seen.get((q, st)) != at}


#: The per-opcode tables :meth:`~deity_informant_evidence.native.MPU.fetch_calls` reads
#: operand bytes by: instruction length and whether they form an address or transfer.
FETCH_TABLES = (LEN.astype(np.uint8).tobytes(), ADDRESSING.astype(np.uint8).tobytes())


def stored_sets(got):
    """``{addr: values}`` of the ``(cells, values)`` of a native ``Stored``."""
    cells, bits = got
    bits = bitsets(bits)
    return {
        a: tuple(np.flatnonzero(b).tolist())
        for a, b in zip(np.frombuffer(cells, np.uint16).tolist(), bits)
    }
