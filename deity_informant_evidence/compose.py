"""What the segments of a call need of the memory and registers before them, and the opcode
tables the native runs note fetches and slots by (docs/planned.md)."""

import collections

import numpy as np

from deity_informant_evidence import components as C
from deity_informant_evidence import facts as F
from deity_informant_evidence.native import REG


def needs(per_segment, sinks=None):
    """``(masks, entry)`` of per-segment learner results (a list of results per segment, in
    call order): ``{cell: bits}`` of the memory some control transfer, address or ``sinks``
    cell of a later call depends on, and per segment ``{loc: bits}`` its runs' such entry
    bits, to a fixed point; a segment's end values need what any later one or call needs."""
    facts = []
    for results in per_segment:
        sites, deps = collections.Counter(), collections.defaultdict(list)
        for r in results:
            si, de = C.bit_facts(r)
            for loc, b in si.items():
                sites[loc] |= b
            for dst, d in de.items():
                deps[dst].extend(d)
        facts.append((sites, deps))
    n = len(facts)
    entry = [collections.Counter() for _ in range(n)]
    masks = collections.Counter(sinks or {})
    grew = True
    while grew:
        grew = False
        for s in reversed(range(n)):
            later = collections.Counter(masks)
            for loc, b in entry[0].items():
                if loc >= REG:
                    later[loc] |= b
            for t in range(s + 1, n):
                for loc, b in entry[t].items():
                    later[loc] |= b
            sites, deps = facts[s]
            got = collections.Counter(sites)
            for dst, need in later.items():
                for src, rows in deps.get(dst, ()):
                    got[src] |= C.through(rows, need)
            for loc, b in got.items():
                if b & ~entry[s][loc]:
                    entry[s][loc] |= b
                    grew = True
                if loc < REG and b & ~masks[loc]:
                    masks[loc] |= b
                    grew = True
    return _nonzero(masks), [_nonzero(e) for e in entry]


def unsettled(per_segment, entry):
    """The memory some run writes a value resting on a bit its segment does not need
    (``per_segment`` and ``entry`` as :func:`needs` takes and gives them): such a value may be
    another at a call that repeats the needed bits, read later or not."""
    out = set()
    for results, need in zip(per_segment, entry):
        needed = np.zeros(REG + 16, np.uint8)
        needed[list(need)] = list(need.values())
        for r in results:
            s = np.frombuffer(r["bit_stored"], np.uint64).astype(np.int64)
            free = s & 0xFF & ~needed[s >> 8 & 0xFFFFFF].astype(np.int64)
            out.update((s[free != 0] >> 32).tolist())
    return out


def _nonzero(bits):
    """``bits`` (``{loc: bits}``) without its empty entries."""
    return {loc: b for loc, b in bits.items() if b}


def tables():
    """The opcode tables the runs note their fetches and slots by (as the native
    ``Observation`` takes them)."""
    return (*F.FETCH_TABLES, *F.SLOT_TABLES)
