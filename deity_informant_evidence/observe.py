"""One observation of an entry's calls: running them (:class:`Watched`), reading off what they
run, access, store and fetch, and the facts of a number of them, nothing more
(docs/facts.md#length-mode)."""

import time

import numpy as np
from deity_informant_analysis import masks as M
from tqdm import tqdm

# pylint: disable-next=no-name-in-module
from deity_informant_6502._execution import (
    Observation,
    decided,
)

from deity_informant_evidence import components as C
from deity_informant_evidence import compose as K
from deity_informant_evidence import facts as F
from deity_informant_evidence import trace
from deity_informant_evidence.facts import Unproven
from deity_informant_evidence.layout import (
    access_fields,
    accesses_of,
    byte_sets,
    edges_of,
    flat,
    int_keys,
)
from deity_informant_evidence.native import REG

#: The calls run whole before the cut is chosen.
LOOK = 64
#: The calls the observation runs before its first model.
FIRST = 1 << 12
#: The values of a byte an input reaches.
EVERY = tuple(range(0x100))


class Bar(tqdm):
    """A progress bar with no monitor thread."""

    monitor_interval = 0


class Watched:
    """One run of the calls of ``pc`` from ``state``, run on as more is asked of it."""

    def __init__(self, state, pc, volatile=()):
        self.state, self.pc = flat(state), pc
        self.volatile = tuple(volatile)
        regs = C.registers(C.machine(self.state))
        self.obs = Observation(self.state, regs, pc, 0, F.MAX_CYCLES, list(K.tables()), LOOK)
        self.obs.skip([a for a in range(0x10000) if self.excluded(a)])
        self.obs.hint_from(0)
        self.seconds = 0.0
        self.hints = 0

    @property
    def calls(self):
        """The calls run."""
        return self.obs.calls

    def run(self, calls, hint=False):
        """Run on to ``calls`` calls, with ``hint`` only to the call after the first entry
        whose state hashes as an earlier entry's did; :class:`Unproven` where one does not
        return."""
        more = calls - self.obs.calls
        t = time.perf_counter()
        with Bar(total=more, desc="observe", unit="call", disable=more <= FIRST << 6) as progress:
            while self.obs.calls < calls:
                n = min(C.CHUNK * 8, calls - self.obs.calls)
                try:
                    self.obs.run(n)
                except RuntimeError as e:
                    raise self.refusal(str(e)) from e
                progress.update(n)
                if hint and self.obs.repeat is not None:
                    break
        self.seconds += time.perf_counter() - t
        return self

    def loads(self, ranges):
        """The instructions of the calls run that load a byte of ``ranges``."""
        keys = int_keys(self.obs.firsts()["accesses"][0])
        at, store, ea = access_fields(keys)
        return at[~store.astype(bool) & M.mask(ranges, size=0x10000)[ea]].tolist()

    def refusal(self, why):
        """The error that refuses the calls run for ``why``:
        :class:`~deity_informant_evidence.facts.Reads`
        where they load a volatile byte, whose answer may bring it about."""
        kind = F.Reads if self.loads(self.volatile) else Unproven
        return kind(f"entry ${self.pc:04X}: {why}")

    def excluded(self, loc):
        """Whether ``loc`` is taken to carry no state: the stack page and the volatile."""
        return loc < REG and self.outside(loc) is not None

    def outside(self, loc):
        """What takes address ``loc`` out of the state, None where nothing does."""
        if loc in C.STACK:
            return "on the stack page"
        return "volatile" if any(a <= loc < b for a, b in self.volatile) else None


def observe(state, pc, volatile=(), calls=FIRST):
    """A :class:`Watched` of ``calls`` calls of ``pc`` from ``state``."""
    return Watched(state, pc, volatile).run(calls)


def noted_facts(seen):
    """The observation's noted facts, with the keys of its accesses and edges."""
    firsts, noted = seen.obs.firsts(), seen.obs.noted()
    noted["accesses"] = int_keys(firsts["accesses"][0])
    noted["edges"] = int_keys(firsts["edges"][0])
    return noted


def frame_of(seen, noted, inputs=False):
    """``(accesses, edges, facts, masks)`` of what ``noted`` holds: ``masks`` the data bytes
    asked for, the scratch candidates, the bytes stored and those of code; a load of a volatile
    byte refused unless ``inputs``."""
    state, pc = seen.state, seen.pc
    acc = accesses_of(noted["accesses"])
    vol = M.mask(seen.volatile, size=0x10000)
    for (q, store), at in acc.items():
        if not (store or inputs) and vol[list(at)].any():
            raise F.Reads(f"entry ${pc:04X} loads a volatile address at ${q:04X}")
    e = noted["edges"]
    edges = set(edges_of(e))
    mine = F.Facts(acc, frozenset({pc} | {q for x in edges for q in x}))
    return (
        acc,
        edges,
        mine,
        byte_masks(state, mine, seen.volatile),
    )


def unread(seen, ranges):
    """:class:`~deity_informant_evidence.facts.Reads` where a call of ``seen`` loads a byte of
    ``ranges``."""
    for q in seen.loads(ranges)[:1]:
        raise F.Reads(f"entry ${seen.pc:04X} loads a volatile address at ${q:04X}")


def byte_masks(state, mine, volatile):
    """``(data, cand, stores, code)`` bool masks of accesses and instructions ``mine``: the
    data bytes whose values are asked for, those loaded and stored, those stored and those of
    code (:func:`~deity_informant_evidence.facts.footprint`)."""
    loaded, stores, code = F.footprint(mine, state)
    data, cand = stores & (~code | loaded), loaded & stores
    for lo, hi in F.exclude(tuple((lo, hi) for lo, hi in volatile)):
        data[lo:hi] = cand[lo:hi] = False
    return data, cand, stores, code


def carried(state, pc, volatile, calls, regs=None):
    """The bytes a value depending on a volatile load reaches in ``calls`` calls of ``pc`` from
    ``state`` and ``regs`` ``(a, x, y, sp, p)`` (default the core's reset values), which run the
    same instructions on the same addresses whatever each such load answers;
    :class:`~deity_informant_evidence.facts.Unproven` where an answer decides one
    (docs/facts.md#inputs).
    """
    if regs is None:
        regs = C.registers(C.machine(flat(state)))
    try:
        sites, free = decided(flat(state), regs, pc, F.MAX_CYCLES, calls, list(volatile))
    except RuntimeError as e:
        raise Unproven(f"entry ${pc:04X}: {e}") from e
    undecided(pc, sites)
    return frozenset(free)


def undecided(pc, sites):
    """:class:`~deity_informant_evidence.facts.Reads` by the first of ``sites`` ``(at, kind,
    address, bits)``
    an input of entry ``pc`` decides."""
    for at, kind, addr, _ in sites[:1]:
        raise F.Reads(decides(pc, at, kind, addr))


def decides(pc, at, kind, addr):
    """What to say of input ``addr`` of entry ``pc`` deciding what the instruction ``at`` does."""
    does = ("load", "store", "transfer", "mapping")[kind]
    return f"entry ${pc:04X}: volatile ${addr:04X} decides the {does} at ${at:04X}"


def placed(noted, acc, stores):
    """``(slots, pairs, open)`` of what ``noted`` holds: each of accesses ``acc`` by its place in
    its instruction, its ``(base, index)``, and the instructions no fixed count splits or some
    call ``stores`` the opcode of."""
    slots = int_keys(noted["slots"])
    twos = int_keys(noted["pairs"])
    bad = set(noted["open"]) | {int(q) for q in np.unique(slots >> 36) if stores[q]}
    at = F.decoded([slots], bad, F.address_of)
    pairs = F.decoded([twos], bad, F.pair_of)
    shut = F.differ(at, acc, bad) | bad
    at = {q: v for q, v in at.items() if q[0] not in shut}
    pairs = {q: v for q, v in pairs.items() if q[0] not in shut}
    return at, pairs, shut


def played(state, pc, volatile, calls):
    """``(Facts, live)`` of ``calls`` calls of ``pc`` from ``state``, ``live`` the bytes loaded
    and stored that some call loads before storing;
    :class:`~deity_informant_evidence.facts.Unproven` where a
    volatile byte a call loads decides an address or a transfer, or a call does not return."""
    seen = Watched(state, pc, volatile).run(calls)
    noted = noted_facts(seen)
    frame = frame_of(seen, noted, inputs=True)
    vol = M.mask(volatile, size=0x10000)
    loads = (list(at) for (_, store), at in frame[0].items() if not store)
    some = any(vol[at].any() for at in loads)
    free = carried(state, pc, volatile, calls) if some else frozenset()
    acc, edges, _, (data, cand, stores, code) = frame
    at, pairs, _ = placed(noted, acc, stores)
    image = np.frombuffer(seen.state, np.uint8)
    held = dict(zip(noted["stored"][0], byte_sets(noted["stored"][1])))
    fetched = dict(zip(noted["fetched"][0], byte_sets(noted["fetched"][1])))
    cells = {
        a: tuple(sorted({int(image[a])} | held.get(a, set())))
        for a in np.flatnonzero(data).tolist()
    }
    fetches = {
        a: tuple(sorted({int(image[a])} | fetched.get(a, set())))
        for a in np.flatnonzero(code & stores).tolist()
    }
    for given in (cells, fetches):
        given.update((a, EVERY) for a in free & given.keys())
    early = set(noted["loaded"])
    spots = np.flatnonzero(cand).tolist()
    dead = frozenset(a for a in spots if a not in early)
    facts = F.Facts(
        accesses=acc,
        executed=frozenset({pc} | {q for e in edges for q in e}),
        edges=frozenset(edges),
        proven={pc: "certificate"},
        certificates=(_record(pc, calls, at, cells, fetches, dead),),
        states=(acc,),
        assumed=(),
        slots=at,
        bases=pairs,
        state_slots=(at,),
        state_bases=(pairs,),
        cells=cells,
        scratch=dead,
        fetches=fetches,
        heights=stack_heights(noted["heights"]),
    )
    return facts, frozenset(a for a in spots if a in early)


def stack_heights(raw):
    """``{pc: frozenset}`` of the stack heights of the native height keys ``raw``."""
    keys = np.frombuffer(raw, np.uint32).astype(np.int64)
    return {q: frozenset(h) for q, h in trace.heights_of(keys).items()}


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _record(pc, calls, slots, cells, fetches, dead):
    """The record of ``calls`` calls played from one start state."""
    return {
        "entry": pc,
        "form": "played",
        "kind": "played",
        "closed": False,
        "calls": int(calls),
        "scope": {"calls": int(calls)},
        "ok": True,
        "assumed": [],
        "slots": len(slots),
        "cells": len(cells),
        "fetches": len(fetches),
        "scratch": len(dead),
        "cost": {
            "calls": int(calls),
            "situations": 0,
            "passes": [{"by": "observe", "calls": int(calls)}],
        },
        "exact": {"claim": "exact", "by": "play", "checked": {"calls": int(calls)}},
    }
