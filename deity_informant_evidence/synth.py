# pylint: disable=too-many-lines
"""Synthetic run facts: the branch sides the song set leaves unrun, taken from certified calls'
entries with only the bits each side needs changed, each accepted call certified.
Every frontier side ends closed, unreachable, needing a byte no state reads, or open
(docs/synth.md)."""

import functools
import hashlib
import time
from contextlib import contextmanager
from itertools import islice
from typing import NamedTuple

import numpy as np
from deity_informant_analysis import frontier as FR
from deity_informant_analysis import masks
from deity_informant_analysis.flow.memory import INDEXED
from deity_informant_6502.isa import (
    MODE_LEN,
    OPCODES,
    STATUS_BITS,
    STORE_MNEMONICS,
    is_rmw,
    is_store,
)
from jennings.memory import NativeMemory
from tqdm import tqdm

from deity_informant_evidence import banksynth
from deity_informant_evidence.core.paths import frontier as _all, join, stored as _stored, unproven
from deity_informant_evidence import components as C
from deity_informant_evidence import facts as F
from deity_informant_evidence import observe
from deity_informant_evidence import planned as P
from deity_informant_evidence import statefacts as S
from deity_informant_evidence import synthconstant as K
from deity_informant_evidence import synthexplain
from deity_informant_evidence import synthjoin as J
from deity_informant_evidence import synthmemo as M
from deity_informant_evidence.facts import (
    MAX_CYCLES,
    Facts,
    Unproven,
    footprint,
    kept_scratch,
    merge,
)
from deity_informant_evidence.layout import (
    NO_DATA,
    ROOT_REGS,
    TAINT_REGS,
    access_fields,
    access_key,
    bitsets,
    flat,
    int_keys,
)
from deity_informant_evidence.native import (
    REG,
    Bounds,
    Engine,
    Need,
    Search,
    Situations,
    Valued,
    Values,
    mpu_of,
)
from deity_informant_evidence.synthcopies import Closing, copy_of, mapped
from deity_informant_evidence.synthdomain import (
    Domain,
    base_key,
    dispatched,
    domain,
    memory,
    proof_args,
    selected,
)
from deity_informant_evidence.synthexplain import Evidence
from deity_informant_evidence.synthresult import OUTCOMES, Run, Side, Synthesized, closed_why

__all__ = [
    "ASSUMED_SYNTHETIC",
    "OUTCOMES",
    "Run",
    "Side",
    "Synthesized",
    "certify_call",
    "explain",
    "join",
    "unproven",
    "report",
    "synth",
]

#: What a synthetic fact rests on, beside the certificate of its state's orbit.
ASSUMED_SYNTHETIC = S.ASSUMED + (
    "a synthetic state is a certified call's entry with only bits the side needs changed, "
    "each within the values its kind of byte may hold",
)
#: Per register location of the taint that a state may change, ``(register, bit of P)``.
REGISTERS = TAINT_REGS
#: The tiers after the native search's, 4 and on, each a method of :class:`_Search`.
LATE = ("selected", "arguments")
#: The most selector bytes in a row the selector tier sets.
SELECTS = 3
#: The most candidates refused for their reads a side keeps for the argument tier, and the
#: most indexes per misread it tries.
ARGUMENTS = 32
INDEXES = 8
#: The most calls the argument tier runs per side searching a byte's values, and the most
#: bytes the call loaded before a misread it searches besides those a candidate changed.
SEARCHES = 2048
NEAR = 4
#: The most candidates a side holds back to try where it would otherwise end ``unread``.
HELD = 1 << 16
#: The modes whose operand alone names the byte accessed, with their instructions' sizes.
_DIRECT = {"zp": 2, "abs": 3}
#: Per opcode, whether its operand names the address it accesses.
_NAMED = np.array([OPCODES[o][1] in _DIRECT if o in OPCODES else False for o in range(256)])
#: The phases :func:`synth` times.
PHASES = ("need", "situations", "candidates", "runs", "certification", "frontier")
_VOLATILE = "loads a volatile address"
_READS = "reads outside the song set"
_MISSES = "does not take the side"
_STORES = "stores outside play's stores and objects"
_CYCLES = "does not return within the cycle budget"
#: The native search's counts of the candidates it refused, by what refused them.
_NATIVE = {
    "misses": _MISSES,
    "cycles": _CYCLES,
    "volatile": _VOLATILE,
    "reads": _READS,
    "stores": _STORES,
}
#: The mnemonics that end straight-line code besides the branches.
_ENDS = frozenset(("BRK", "JAM", "JMP", "JSR", "RTI", "RTS"))


def _machine(mem, regs):
    m = mpu_of(NativeMemory(mem))
    m.mpu.x, m.mpu.y, m.mpu.p = regs
    return m


def _run(mem, regs, pc, cycles=MAX_CYCLES):
    """``(pcs, log, returned)`` of one call of ``pc`` from ``mem`` and ``regs``, of at most
    ``cycles``."""
    m = _machine(mem, regs)
    trace, log = m.run_to_rts_accesses(pc, 0, cycles)
    return np.asarray(trace.pc, np.int64), np.asarray(log, np.int64), m.pc == 2


def _based(mem, regs, pc):
    """``(pc, store, addr, base)`` per data access of one call of ``pc`` from ``mem`` and
    ``regs``: ``base`` an indexed mode's operand, ``(zp),Y``'s pointer word, else ``addr``."""
    _, log, bases = _machine(mem, regs).run_to_rts_accesses(pc, 0, MAX_CYCLES, bases=True)
    at, store, ea = access_fields(np.asarray(log, np.int64))
    return at, store, ea, np.asarray(bases, np.int64)


class _Loads:
    """The loads of a call by the ``store`` flags and addresses ``ea`` of its accesses, and the
    values memory ``mem`` holds where they read."""

    def __init__(self, store, ea, mem):
        self.store, self.ea = store, ea
        self.at = np.flatnonzero(store == 0)
        self.addr = ea[self.at]
        self.value = np.frombuffer(mem, np.uint8, 0x10000)[self.addr]
        self.of = {}

    def held(self, value, k):
        """The address of the last load before access ``k`` whose byte holds ``value``."""
        if value not in self.of:
            self.of[value] = np.flatnonzero(self.value == value)
        of = self.of[value]
        i = int(self.at[of].searchsorted(k)) if of.size else 0
        return int(self.addr[of[i - 1]]) if i else None

    def near(self, ks, skip):
        """The bytes off the stack page and not in ``skip`` that the loads read before each of
        the accesses ``ks``, ascending: the last before the first of them first, then the
        next's."""
        out, seen = set(), 0
        for end in self.at.searchsorted(ks).tolist():
            for a in self.addr[seen:end][::-1].tolist():
                if a not in skip and a not in C.STACK and a not in out:
                    out.add(a)
                    yield a
            seen = end

    def overwritten(self, a):
        """Whether the call stores byte ``a`` before it loads it."""
        return bool(self.store[np.argmax(self.ea == a)])


def certify_call(state, pc, volatile, regs=(0, 0, 0)):  # pylint: disable=too-many-locals
    """The :class:`~deity_informant_evidence.facts.Facts` of one call of entry ``pc`` with ``A =
    0`` from
    ``state`` and ``regs`` ``(x, y, p)``, its certificate the call run again and seen alike;
    :class:`~deity_informant_evidence.facts.Unproven` where it does not return, loads a volatile
    byte or differs.
    """
    image = flat(state)
    pcs, log, returned = _run(image, regs, pc)
    if not returned:
        raise Unproven(f"entry ${pc:04X} does not return within {MAX_CYCLES} cycles")
    again, twice, _ = _run(image, regs, pc)
    if not (np.array_equal(pcs, again) and np.array_equal(log, twice)):
        raise Unproven(f"entry ${pc:04X}: the call run again differs")
    at, store, ea = access_fields(log)
    vol = masks.mask(volatile, size=0x10000)
    free = frozenset()
    if vol[ea[store == 0]].any():
        free = observe.carried(image, pc, volatile, 1, (0, *regs[:2], C.machine(image).sp, regs[2]))
    acc = {}
    for q, w, a in set(zip(at.tolist(), store.astype(bool).tolist(), ea.tolist())):
        acc.setdefault((q, w), set()).add(a)
    acc = {k: frozenset(v) for k, v in sorted(acc.items())}
    edges = frozenset(zip(pcs[:-1].tolist(), pcs[1:].tolist()))
    _, wrote, code = footprint(Facts(acc, frozenset(pcs.tolist())), image)
    keep = ~vol
    keep[C.STACK.start : C.STACK.stop] = False
    fetched, cells, pairs = _valued(image, regs, pc, code & wrote, wrote & ~code & keep)
    for given in (fetched, cells):
        given.update((a, observe.EVERY) for a in free & given.keys())
    k, more = _slot_keys(image, regs, pc)
    bad = {int(q) for q in np.unique(k >> 36) if code[q] and wrote[q]}
    slots = F.decoded([k], bad, F.address_of)
    bases = F.decoded([pairs, more], bad, F.pair_of)
    first = {}
    for w, a in zip(store.tolist(), ea.tolist()):
        first.setdefault(a, w)
    loaded = {a for a, w in zip(ea.tolist(), store.tolist()) if not w}
    record = {
        "how": "call",
        "state": hashlib.sha256(image + bytes(regs)).hexdigest(),
        "regs": list(regs),
        "calls": 1,
        "ok": True,
        "accesses": int(sum(len(v) for v in acc.values())),
        "edges": len(edges),
    }
    return Facts(
        accesses=acc,
        executed=frozenset(pcs.tolist()) | {pc},
        edges=edges,
        proven={pc: "call"},
        certificates=(record,),
        states=(acc,),
        assumed=S.ASSUMED,
        slots=slots,
        bases=bases,
        state_slots=(slots,),
        state_bases=(bases,),
        cells=cells,
        scratch=frozenset(a for a, w in first.items() if w and a in loaded and keep[a]),
        fetches=fetched,
    )


def _valued(image, regs, pc, code, data):
    """``(fetches, cells, pairs)`` of the call: each byte of bool ``code`` it fetches with the
    values it held then and in ``image``, each byte of bool ``data`` with its start value and
    every value the call stores, and the call's pair keys."""
    got = Valued(
        np.asarray(code, np.uint8).tobytes(), image, *F.FETCH_TABLES, image, *F.SLOT_TABLES, True
    )
    got.store(np.asarray(data, np.uint8).tobytes(), image)
    _machine(image, regs).value_calls(got, pc, 0, MAX_CYCLES, 1)
    addrs, raw, seen, _ = got.cells()
    addrs = np.frombuffer(addrs, np.uint16).tolist()
    rows = bitsets(raw) if addrs else np.zeros((0, 256), bool)
    fetched = {
        a: tuple(sorted(set(np.flatnonzero(r).tolist()) | {image[a]}))
        for a, r, s in zip(addrs, rows, seen)
        if s
    }
    return fetched, F.stored_sets(got.stored()), int_keys(got.pairs()[0])


def _slot_keys(image, regs, pc):
    """``(slots, pairs)``: the keys of the call's data accesses and pairs, as
    :data:`deity_informant_evidence.facts.SLOT_TABLES` place them."""
    _, keys, pairs, _ = _machine(image, regs).slot_calls(
        pc, 0, MAX_CYCLES, 1, image, *F.SLOT_TABLES
    )
    return int_keys(keys), int_keys(pairs)


def _takes(pcs, branch, target):
    hit = np.flatnonzero(pcs[:-1] == branch)
    return bool(hit.size) and bool((pcs[hit + 1] == target).any())


class _Clock:
    """Seconds spent per phase (:data:`PHASES`), in all and per side."""

    def __init__(self):
        self.total = dict.fromkeys(PHASES, 0.0)

    @contextmanager
    def __call__(self, phase, side=None):
        start = time.perf_counter()
        try:
            yield
        finally:
            took = time.perf_counter() - start
            self.total[phase] += took
            if side is not None:
                side[phase] = side.get(phase, 0.0) + took


def _owners(ends, at):
    """The classes, ascending, holding positions ``at`` of a log paged at ``ends``."""
    return np.unique(np.searchsorted(ends, at, side="right")).tolist()


class _Source:
    """The entry states of certified calls as situations
    (:class:`~deity_informant_evidence.native.Situations`),
    each with its call's accesses and instructions, and the values calls are entered with per
    register location. ``signature`` tells two sources apart: the label and, for a synthetic
    call, its state."""

    def __init__(self, label, situations, regs, state=()):
        self.label, self.situations, self.regs = label, situations, regs
        self.signature = (label, *state)

    @functools.cached_property
    def _log(self):
        pcs, store, addr, ends = self.situations.accesses()
        return (
            np.frombuffer(pcs, np.uint16),
            np.frombuffer(store, bool),
            np.frombuffer(addr, np.uint16),
            int_keys(ends),
        )

    pcs = property(lambda self: self._log[0])
    store = property(lambda self: self._log[1])
    addr = property(lambda self: self._log[2])
    ends = property(lambda self: self._log[3])

    def call(self, cls):
        """``(pcs, store, addr)`` of situation ``cls``'s call."""
        at = slice(int(self.ends[cls - 1]) if cls else 0, int(self.ends[cls]))
        return self.pcs[at], self.store[at], self.addr[at]

    def accesses(self, cls):
        """The access log of situation ``cls``'s call."""
        pcs, store, addr = (f.astype(np.int64) for f in self.call(cls))
        return access_key(pcs, store, addr)

    def situation(self, cls):
        """``(mem, (x, y, p))`` of situation ``cls``."""
        return self.situations.memory(cls), self.situations.regs(cls)


def _censused(label, mem, pc, calls):
    """A start state's certified calls as situations: the first call of each class of its
    certificate's calls, the inputs answering as the image holds them, up to one those
    answers never end."""
    ran = C.Calls(mem, pc, list(REGISTERS), max_cycles=MAX_CYCLES)
    try:
        ran.run(max(calls, 1))
    except RuntimeError:
        if ran.calls <= 1:
            return _entered(label, [], pc)
        ended = ran.calls - 1
        ran = C.Calls(mem, pc, list(REGISTERS), max_cycles=MAX_CYCLES).run(ended)
    rows = ran.rows()
    regs = {loc: set(rows[:, k].tolist()) for k, loc in enumerate(REGISTERS)}
    return _Source(label, Situations.of_census(mem, ran.census, pc, MAX_CYCLES), regs)


def _entered(label, entries, pc, state=()):
    """The ``entries`` ``(mem, (x, y, p))`` as situations."""
    regs = {
        loc: {_value(None, at, loc) for at in {regs for _, regs in entries}} for loc in REGISTERS
    }
    return _Source(label, Situations.of_entries(entries, pc, MAX_CYCLES), regs, state)


def _xyp(regs):
    """``(x, y, p)`` of registers by PcodeVM index."""
    p = 0x30
    for i, bit in STATUS_BITS:
        p |= (regs[i] & 1) << bit
    return regs[1], regs[2], p


def _entries(seen):
    """``[(mem, (x, y, p))]``: per class of run ``seen`` (an
    :class:`~deity_informant_evidence.observe.Watched`)
    met, its image with the class's feed off the stack laid on, entered with the registers of
    its run where that run starts a call, else with the start state's."""
    image = np.frombuffer(seen.state, np.uint8)
    m = C.machine(seen.state)
    start = (m.x, m.y, m.p)
    out = []
    for seg, _, regs, feed in seen.obs.classes():
        mem = image.copy()
        for a, v in feed:
            if not C.STACK.start <= a < C.STACK.stop:
                mem[a] = v
        out.append((mem.tobytes(), _xyp(bytes(regs)) if seg == 0 else start))
    return out


def _source(label, mem, pc, record, volatile):
    """The situations of a start state from its certificate ``record``: where a closed unit
    certified it, each distinct entry of the classes of run its one observation and closures
    met (:func:`_entries`), no call replayed; else its certified calls."""
    if record.get("closed"):
        seen = P.follow(mem, pc, volatile, P.LIMIT)[1]
        return _entered(label, list(dict.fromkeys(_entries(seen))), pc)
    return _censused(label, mem, pc, record["calls"])


class _Covers:
    """A relation of :func:`deity_informant_analysis.frontier.need` whose covers are each evaluated
    once."""

    def __init__(self, relation):
        self.relation, self.kept = relation, {}

    def __getitem__(self, key):
        key = tuple(key)
        if key not in self.kept:
            try:
                self.kept[key] = self.relation[key]
            except KeyError:
                self.kept[key] = None
        if self.kept[key] is None:
            raise KeyError(key)
        return self.kept[key]


def _need(image, executed, edges, side, fetches, kept=None):
    """:func:`deity_informant_analysis.frontier.need` of ``side`` by rows, its relation's covers
    kept: by
    ``kept``, where given, for every need of the side with the same chain, roots and bytes."""
    need = FR.need(image, executed, edges, side, fetches=fetches, rows=True)
    if need.relation is None:
        return need
    covers = _Covers(need.relation)
    if kept is not None:
        code = {(q + i) & 0xFFFF for q in need.path for i in range(MODE_LEN[OPCODES[image[q]][1]])}
        forms = frozenset((a, tuple(fetches[a])) for a in code & set(fetches))
        key = (tuple(side[:2]), need.conditions, need.path, need.roots, forms)
        covers = kept.setdefault(key, covers)
    return need._replace(relation=covers)


class _Context(NamedTuple):
    image: bytes
    pc: int
    volatile: tuple
    dom: Domain
    entry_regs: dict
    values: Values
    bounds: Bounds
    engine: Engine
    bases: dict
    dispatch: tuple = ()
    runs: object = None
    handlers: dict = None


def _apply(mem, regs, changes):
    """``(mem, regs)`` with ``changes`` made."""
    mem, regs = bytearray(mem), list(regs)
    for loc, _, v in changes:
        if loc >= REG:
            r, bit = REGISTERS[loc]
            i = "xyp".index(r)
            regs[i] = v if bit is None else regs[i] & ~(1 << bit) | v << bit
        else:
            mem[loc] = v
    return bytes(mem), tuple(regs)


def _chooses(image, q, nxt):
    """Whether the chain's instruction at ``q``, followed in it by ``nxt``, chooses its way by
    data: a branch, an indirect ``JMP``, or a ``JMP`` or ``JSR`` its operand does not send
    to ``nxt`` (a patched transfer)."""
    op = image[q]
    if OPCODES[op][1] == "rel" or op == 0x6C:
        return True
    return op in (0x4C, 0x20) and nxt != image[(q + 1) & 0xFFFF] | image[(q + 2) & 0xFFFF] << 8


def _reach_pcs(image, need):
    """The instructions of the side's chain that access data after its last branch or
    patched transfer whose way the side does not need: a call that makes one of their
    accesses reaches the branch, or takes a way of the chain the side's cubes then take."""
    path, ways = list(need.path[:-1]), {c[0] for c in need.conditions}
    for k in range(len(path) - 1, -1, -1):
        if _chooses(image, path[k], need.path[k + 1]) and path[k] not in ways:
            path = path[k + 1 :]
            break
    return {q for q in path if OPCODES[image[q]][1] not in NO_DATA}


class _Search:
    """The candidates tried on one side, what refused them, and the time spent per phase."""

    def __init__(self, side, need, ctx):
        self.side, self.need, self.ctx = side, need, ctx
        self.tried = dict.fromkeys(
            (
                "situations",
                "keys",
                "untainted",
                "candidates",
                "certified",
                "selectors",
                "arguments",
                "held",
            ),
            0,
        )
        self.refused, self.unread, self.sources = {}, set(), 0
        self.time, self.carried = {}, set()
        self.seeds, self.site_pcs = set(), {}
        self.proposed, self.overwritten, self.last = {}, set(), None
        self.misread, self.misreads, self.searches, self.admitted = (), {}, 0, ()
        #: The bounds that left a candidate untried; of the source searched, the reads refused
        #: before it and the misreads no argument mends.
        self.spent, self.reads, self.settled = set(), 0, 0
        #: The last candidate's call by its bases (:func:`_based`), where a check took them.
        self.based = None
        self.overreads = ()
        self.native = Search(side, HELD)

    @property
    def groups(self):
        """``{(changed locations, refusal): [count, first changes]}``, at most
        :data:`~deity_informant_evidence.synthexplain.GROUPS` of the refused candidates' groups."""
        return {(locs, why): [n, first] for locs, why, n, first in self.native.groups}

    def enter(self, k):
        """Search source ``k`` next, no misread of it kept."""
        self.misreads, self.sources = {}, k
        self.reads, self.settled = self.refused.get(_READS, 0), 0

    @functools.cached_property
    def barred(self):
        """The instructions every call taking the side runs next (:func:`_straight`), of bytes
        no candidate changes, with a load that reads no byte a call may
        (:attr:`~deity_informant_evidence.native.Bounds.accepts`) whatever its index, nor goes
        through a base
        the song set reads through there, past whose reads it may (:meth:`_overreads`)."""
        image, dom = self.ctx.image, self.ctx.dom
        out = set()
        for q, _, at in _straight(image, dom.written, self.side[1]):
            if any(dom.kind(a) not in ("fixed", "dispatch table") for a in at):
                break
            through = {b for b, _ in self.ctx.bases.get(q, ())}
            loads = [a for b, a in _reachable(image, q) if b not in through]
            if not all(any(self.ctx.bounds.accepts(q, a)) for a in loads):
                out.add(q)
        return frozenset(out)

    def unkept(self):
        """Note the bound that kept a candidate of the source refused for its reads from
        :meth:`arguments`, where one did."""
        self.absorb()
        kept = self.settled + sum(map(len, self.misreads.values()))
        if self.refused.get(_READS, 0) - self.reads > kept:
            self.spent.add("SEARCHES" if self.searches >= SEARCHES else "ARGUMENTS")

    def absorb(self):
        """Add what the native search counted since."""
        counts, proposed, overwritten = self.native.take()
        for name, why in _NATIVE.items():
            if n := counts.pop(name):
                self.refused[why] = self.refused.get(why, 0) + n
        for name, n in counts.items():
            self.tried[name] += n
        for k, n in proposed.items():
            self.proposed[k] = self.proposed.get(k, 0) + n
        self.overwritten.update(overwritten)
        self.unread.update(self.native.unread)

    def ran(self, src, cls, changes):
        """:func:`_run` of ``changes`` on situation ``cls`` of ``src``, kept by the context's
        :class:`.synthmemo.Runs`."""
        key = (src.signature, cls, tuple(changes))
        return self.ctx.runs.get(
            key, lambda: _run(*_apply(*src.situation(cls), changes), self.ctx.pc)
        )

    def refusal(self, src, cls, changes):
        """Why the call of ``changes`` on situation ``cls`` of ``src`` is refused before its
        accesses are looked at: it does not take the side, or does not return; else None."""
        taken, returned = self.ctx.engine.way(src.situations, cls, changes, self.side)
        if not taken:
            return _MISSES
        return None if returned else _CYCLES

    def refuse(self, why, addrs=(), detail=""):
        self.refused[why] = self.refused.get(why, 0) + 1
        self.unread.update(addrs)
        self.last = f"{why} ({detail})" if detail else why

    def _note(self, changes):
        """Count a refused candidate under its changed locations and refusal."""
        self.native.refused(changes, self.last)

    def _handlers(self, mem):
        """``[(loads, entries)]``: per resolved dispatch, its loads and the entries giving its
        handlers where ``mem``'s tables hold them: of the side's own dispatch, its target; of
        another, those whose straight-line code stores a byte the side's chain reads by name,
        not song data (:func:`_named_reads`)."""
        if not self.ctx.dispatch:
            return []
        dom, image = self.ctx.dom, self.ctx.image
        cells = {
            r.at for r in self.need.roots if "value" in r.uses and r.kind in ("cell", "operand")
        } | _named_reads(image, self.need.path)
        stores = self.ctx.handlers if self.ctx.handlers is not None else {}
        cells = {a for a in cells if not dom.song[a]}
        out = []
        for d, (loads, by) in zip(self.ctx.dispatch, selected(self.ctx.dispatch, mem)):
            if d["pc"] == self.side[0]:
                values = sorted(by.get(self.side[1], ()))
            else:
                values = sorted(
                    i
                    for t, ix in by.items()
                    if cells & _stores_of(stores, image, dom.written, t)
                    for i in ix
                )
            if values:
                out.append((loads, values))
        return out

    def selected(self, src, cls):
        """Per dispatch of :meth:`_handlers`, each entry giving a handler set at each selector
        byte of the call (:meth:`_sites`) and the next ones its load reads
        (:meth:`_selects`)."""
        out = {}
        mem = src.situations.memory(cls) if self.ctx.dispatch else b""
        for loads, values in self._handlers(mem):
            for site, a in sorted(_sites(mem, src.accesses(cls), loads)):
                for s in values:
                    out.update(dict.fromkeys(self._selects(src, cls, site, a, s)))
        self.tried["selectors"] += len(out)
        return list(out)

    def seeded(self, src):
        """``[cls]``: for the selector tier, the situations of ``src`` whose call
        reads a selector byte before a dispatch of :meth:`_handlers`, one per selector load and
        byte not seen before; the selector loads are those of the first class dispatching."""
        out = {}
        for loads, _ in self._handlers(self.ctx.image):
            q = loads[0][0]
            hits = np.flatnonzero((src.pcs == q) & ~src.store)
            if not hits.size:
                continue
            classes = _owners(src.ends, hits)
            if q not in self.site_pcs:
                mem, log = src.situations.memory(classes[0]), src.accesses(classes[0])
                self.site_pcs[q] = sorted({pc for pc, _ in _sites(mem, log, loads)})
            for cls in classes:
                for key in _selector_reads(src, cls, q, self.site_pcs[q]):
                    if key not in self.seeds:
                        self.seeds.add(key)
                        out.setdefault(cls, None)
        return list(out)

    def _selects(self, src, cls, site, a, s):
        """The byte ``a`` load ``site`` reads set to ``s``, then with the call rerun so changed,
        the next byte it reads after ``a`` set too, and so on: one candidate per run length up to
        :data:`SELECTS`, each change one the domain allows, or any value of a byte only init
        varies (:meth:`_admits`)."""
        out, changes, seen = [], (), set()
        while a is not None and a not in seen:
            seen.add(a)
            if src.situations.peek(cls, [a]) != [s]:
                if not self._admits(a, s):
                    break
                if len(seen) > SELECTS:
                    self.spent.add("SELECTS")
                    break
                changes += ((a, 0xFF, s),)
                out.append(changes)
            a = self._read_after(src, cls, changes, site, a)
        return out

    def _read_after(self, src, cls, changes, site, a):
        """The address load ``site`` reads next after ``a`` in the call of ``changes`` on
        situation ``cls`` of ``src``, or None."""
        indirect = OPCODES[self.ctx.image[site]][1] in ("indx", "indy")
        return self.ctx.engine.after(src.situations, cls, changes, site, a, indirect)

    def _admits(self, a, v):
        """Whether selector byte ``a`` may be set to ``v``: where the domain allows it, or ``a``
        is a byte play never stores that only the states' inits vary, which a selector may set
        to any command."""
        return a in self.ctx.dom.init or self.ctx.dom.holds(a, v)

    def carried_changes(self, template, src, cls):
        """``template``'s changes (``(loc, mask, value)``) made on a situation: each
        location's ``mask`` bits set to ``value``'s, where its values allow; None where one
        does not, or none changes anything."""
        out = []
        held = src.situations.peek(cls, [loc for loc, _, _ in template])
        for (loc, mask, value), cur in zip(template, held):
            v = cur & ~mask | value & mask
            if v == cur:
                continue
            if loc >= REG:
                if loc not in REGISTERS or v not in self.ctx.entry_regs.get(loc, ()):
                    return None
            elif not self.ctx.dom.holds(loc, v):
                return None
            out.append((loc, mask, v))
        return tuple(out) or None

    def attempt(
        self, src, cls, changes, clock, *, screened=False
    ):  # pylint: disable=too-many-arguments
        """:meth:`accept` of ``changes`` on situation ``cls`` of ``src`` where their call takes
        the side and returns, and with ``screened`` (``src`` the source searched) passes the
        native search's screen of its loads; else None, the refusal noted."""
        self.tried["candidates"] += 1
        with clock("runs", self.time):
            why = self.refusal(src, cls, changes)
            if screened and why is None:
                if not self.native.screened(self.ctx.engine, cls, changes, self.keeps()):
                    return None
        if why is None:
            return self.accept(src, cls, changes, clock)
        self.refuse(why)
        self._note(changes)
        return None

    def accept(self, src, cls, changes, clock):
        """``(state, regs, facts)`` where the call of ``changes`` on situation ``cls`` of
        ``src``, which takes the side and returns, loads no volatile byte and reads and stores
        only where the song set does, its one call then certified; else None, the refusal
        noted."""
        self.misread, self.based = (), None
        with clock("runs", self.time):
            mem, regs = _apply(*src.situation(cls), changes)
            ok = self._checked(*self.ran(src, cls, changes), changes, (mem, regs))
        if not ok:
            self._note(changes)
            if self.last == _READS and self.misread:
                self._keep_misread(cls, changes, mem, regs)
            return None
        self.tried["certified"] += 1
        with clock("certification", self.time):
            try:
                facts = certify_call(mem, self.ctx.pc, self.ctx.volatile, regs)
            except Unproven as e:
                self.refuse(f"not certified ({str(e).split(':', maxsplit=1)[0]})")
                self._note(changes)
                return None
        return mem, regs, facts

    def keeps(self):
        """Whether a candidate refused for its reads is still kept for :meth:`arguments`, which
        gives none once the side's :data:`SEARCHES` calls are run."""
        return self.searches < SEARCHES and sum(map(len, self.misreads.values())) < ARGUMENTS

    def _keep_misread(self, cls, changes, mem, regs):
        """Keep a candidate refused for its reads, with its call's accesses and their bases
        (:func:`_based`) and the indexed loads it misread, for :meth:`arguments`, at most
        :data:`ARGUMENTS` per side; one misread by an instruction of :attr:`barred` only counted,
        since no argument mends it."""
        if any(q in self.barred for (q, _), _ in self.misread[3]):
            self.settled += 1
        elif self.keeps():
            based = self.based or _based(mem, regs, self.ctx.pc)
            self.misreads.setdefault(cls, []).append((changes, mem, based, self.misread[3]))

    def arguments(self, src, cls):
        """Each candidate of situation ``cls`` of ``src`` refused for an indexed or indirect
        load outside the song set's, with its index (address less base) moved to those the load
        is mended at (:attr:`~deity_informant_evidence.native.Bounds.mends`; at most
        :data:`INDEXES`): by the
        byte the call last loaded holding it or a byte the candidate changed shifted as far, else
        by a byte searched (:meth:`_searched`); each kept where its call then reads there
        (:meth:`_lands`)."""
        out = {}
        image = self.ctx.image
        kept = self.misreads.get(cls, ())
        if kept and self.searches >= SEARCHES:
            self.spent.add("SEARCHES")
            return []
        for changes, changed, (_, store, ea, bases), misread in kept:
            done = {loc: (m, v) for loc, m, v in changes}
            pcs = {q for (q, _), _ in misread}
            loads = _Loads(store, ea, changed)
            moved, beyond, wanted = {}, set(), {}
            for (q, a), k in misread:
                base = int(bases[k])
                index = (a - base) & _wrap(image, q)
                if index >= 0x100:
                    continue
                if (q, base) not in wanted:
                    mended = self.ctx.bounds.mends(q, _indexed(image, q, base))
                    wanted[q, base] = np.flatnonzero(mended).tolist()
                want = sorted(wanted[q, base], key=lambda w, i=index: (abs(w - i), w))
                byte = loads.held(index, k)
                srcs = [] if byte is None or byte in C.STACK else [(byte, 0)]
                srcs += [(loc, changed[loc] - index) for loc in done if loc < REG]
                for b, by in srcs:
                    moved.update(dict.fromkeys((b, (w + by) & 0xFF) for w in want[:INDEXES]))
                    beyond.update((b, (w + by) & 0xFF) for w in want[INDEXES:])

            def may(byte, v, done=done):
                m, v0 = done.get(byte, (0, 0))
                return (v ^ v0) & m == 0 and self._admits(byte, v)

            got = [
                (*(c for c in changes if c[0] != byte), (byte, 0xFF, v))
                for byte, v in moved
                if may(byte, v)
            ]
            got = [c for c in got if self._lands(src, cls, c, pcs)]
            if not got:
                near = loads.near([k for _, k in misread], done)
                got = self._searched((src, cls), changes, changed, pcs, list(islice(near, NEAR)))
                if any(self._reaches((src, cls), changes, changed, loads, a) for a in near):
                    self.spent.add("NEAR")
            elif any(may(*m) for m in beyond - moved.keys()):
                self.spent.add("INDEXES")
            out.update(dict.fromkeys(got))
        self.tried["arguments"] += len(out)
        return list(out)

    def _lands(self, src, cls, changes, pcs):
        """Whether ``changes`` on situation ``cls`` of ``src`` give a call taking the side whose
        loads at ``pcs`` all read where that mends them
        (:attr:`~deity_informant_evidence.native.Bounds.mends`), one call run of at most
        :data:`SEARCHES` per
        side."""
        if self.searches >= SEARCHES:
            self.spent.add("SEARCHES")
            return False
        self.searches += 1
        return self.ctx.engine.lands(
            src.situations, cls, changes, self.side, sorted(pcs), self.ctx.bounds
        )

    def _reaches(self, at, changes, changed, loads, a):
        """Whether the entry value of byte ``a`` may be another and the call of ``changes`` on
        situation ``at`` takes it: it loads ``a`` before it stores it, or runs it."""
        if not self.ctx.dom.values(a, changed[a], 0xFF):
            return False
        if not loads.overwritten(a):
            return True
        return bool(_instruction_bytes(self.ctx.image, self.ran(*at, changes)[0])[a])

    def _searched(self, at, changes, changed, pcs, near):
        """The candidates of situation ``at`` with a byte of ``near`` the call loaded before its
        misreads, or one ``changes`` changed (its changed bits kept), set to a value that
        :meth:`_lands`: at most :data:`INDEXES`."""
        out = []
        for loc, m, v0 in [(a, 0, 0) for a in near] + [c for c in changes if c[0] < REG]:
            rest = tuple(c for c in changes if c[0] != loc)
            for v in range(0x100):
                if v == changed[loc] or (v ^ v0) & m or not self._admits(loc, v):
                    continue
                if self.searches >= SEARCHES or len(out) >= INDEXES:
                    self.spent.add("SEARCHES" if self.searches >= SEARCHES else "INDEXES")
                    return out
                cand = rest + ((loc, 0xFF, v),)
                if self._lands(*at, cand, pcs):
                    out.append(cand)
        return out

    def _checked(
        self, pcs, log, returned, changes, state=None
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Whether the call (from ``state``, memory and registers) takes the side, returns,
        loads no volatile byte, loads only where the song set does at the same base, a byte it
        stored before, a byte of an object play stores into, by a load whose operand names it
        a constant byte the changes leave alone, or past its reads (:meth:`_overreads`), and
        stores only where play may (:meth:`_named`); else the first refusal noted."""
        if not _takes(pcs, *self.side):
            self.refuse(_MISSES)
            return False
        if not returned:
            self.refuse(_CYCLES)
            return False
        dom, image = self.ctx.dom, self.ctx.image
        at, store, ea = access_fields(log)
        stack = (ea >= C.STACK.start) & (ea < C.STACK.stop)
        loads = (store == 0) & ~stack
        if dom.unmet()[ea[loads]].any():
            self.refuse(_VOLATILE)
            return False
        free = dom.storable | dom.constant
        free[[loc for loc, _, _ in changes if loc < REG and not dom.storable[loc]]] = False
        named = _NAMED[np.frombuffer(image, np.uint8, 0x10000)[at]]
        constant = dom.constant[ea] & ~dom.storable[ea]
        loads &= ~(free[ea] & (named | ~constant)) & ~_stored_before(ea, store)
        bad = set()
        for q, a in set(zip(at[loads].tolist(), ea[loads].tolist())):
            reach = dom.reach.get(base_key(image, q))
            if a not in reach if reach is not None else not (dom.loaded[a] or dom.written[a]):
                bad.add(a)
        self.overreads = self._overreads(bad, (at, ea, loads), changes, state) if bad else ()
        if bad and not self.overreads:
            first = {}
            for k in np.flatnonzero(loads).tolist():
                if int(ea[k]) in bad:
                    first.setdefault((int(at[k]), int(ea[k])), k)
            self.misread = (at, store, ea, sorted(first.items(), key=lambda kv: kv[1]))
            self.refuse(_READS, bad)
            return False
        stores = (store == 1) & ~stack
        stores &= ~(dom.storable[ea] | dom.volatile[ea])
        strays = set(zip(at[stores].tolist(), ea[stores].tolist()))
        pairs = {(q, a) for q, a in strays if not self._named(q, a)}
        ran = _instruction_bytes(image, pcs)
        shown = {(q, a) for q, a in pairs if _free(dom, q, a)}
        free = sorted((q, a) for q, a in shown if not ran[a])
        out = sorted(pairs - set(free))
        if out:
            self.refuse(_STORES, detail=_outside(out, dom))
            if not shown:
                self.native.stray(list(strays), self.last)
            return False
        self.admitted = tuple(free)
        return True

    def _overreads(self, bad, log, changes, state):
        """``((pc, base, address), ...)``: the loads of ``bad`` bytes, read past the song set's
        reads where every one goes through a base (:func:`_based`) the song set reads through
        at that load and reads a byte the domain leaves alone at its image value: fixed, no
        code, volatile, stack, table or object byte, none a song loads or play stores, none the
        changes set; else ``()``."""
        dom, image = self.ctx.dom, self.ctx.image
        mine = {loc for loc, _, _ in changes}
        if state is None or any(a in mine or not _left_alone(dom, image, state[0], a) for a in bad):
            return ()
        at, ea, loads = log
        based = self.based = _based(*state, self.ctx.pc)
        if not (np.array_equal(based[0], at) and np.array_equal(based[2], ea)):
            return ()
        out = set()
        for k in np.flatnonzero(loads & np.isin(ea, sorted(bad))).tolist():
            q, base = int(at[k]), int(based[3][k])
            if base not in {b for b, _ in self.ctx.bases.get(q, ())}:
                return ()
            out.add((q, base, int(ea[k])))
        return tuple(sorted(out))

    def _named(self, q, a):
        """Whether the store at ``q`` to ``a`` is play's own store of a byte its code names:
        a direct store whose instruction bytes play never patches, to its operand's address."""
        image, dom = self.ctx.image, self.ctx.dom
        mode = OPCODES[image[q]][1]
        if mode not in _DIRECT:
            return False
        size = _DIRECT[mode]
        at = [(q + i) & 0xFFFF for i in range(size)]
        operand = int.from_bytes(bytes(image[b] for b in at[1:]), "little")
        return operand == a and not dom.written[at].any()

    def ended(self):
        """``(outcome, why)`` of a side no candidate closed."""
        t = self.tried
        if not t["situations"]:
            return "open", "no certified call executes the branch"
        reads = self.refused.get(_READS, 0)
        if not self.spent and reads and reads == t["candidates"] - self.refused.get(_MISSES, 0):
            return "unread", "needs " + ", ".join(f"${a:04X}" for a in sorted(self.unread))
        refused = ", ".join(f"{n} {w}" for w, n in sorted(self.refused.items()))
        return "open", (
            f"{t['situations']} situations, {t['keys']} distinct on the needed bits "
            f"({t['untainted']} with no variable entry bit reaching the branch), "
            f"{t['candidates']} candidates"
            + (f"; refused: {refused}" if refused else "")
            + (f"; stopped at {', '.join(sorted(self.spent))}" if self.spent else "")
        )


def _straight(image, written, pc):
    """``(pc, opcode, bytes)`` per instruction of the straight-line code at ``pc``, up to its
    first branch, transfer or instruction play patches."""
    q, seen = pc, set()
    while q not in seen and image[q] in OPCODES:
        seen.add(q)
        op = image[q]
        name, mode = OPCODES[op]
        at = [(q + i) & 0xFFFF for i in range(MODE_LEN[mode])]
        if mode == "rel" or name in _ENDS or written[at].any():
            break
        yield q, op, at
        q = (q + len(at)) & 0xFFFF


def _wrap(image, q):
    """The mask of the addresses the instruction at ``q`` indexes to."""
    return 0xFF if OPCODES[image[q]][1] in ("zpx", "zpy") else 0xFFFF


def _indexed(image, q, base):
    """The address the instruction at ``q`` reaches from ``base`` per value of its index."""
    return [(base + i) & _wrap(image, q) for i in range(0x100)]


def _reachable(image, q):
    """``[(base, addresses)]`` per load of the instruction at ``q`` from a ``base`` its bytes
    fix: the addresses it reads over every value of its index. Of an indirect mode those are
    its pointer's loads, not the one through it."""
    mode = OPCODES[image[q]][1]
    if mode in NO_DATA:
        return []
    lo, hi = image[(q + 1) & 0xFFFF], image[(q + 2) & 0xFFFF]
    if mode == "indx":
        return [(None, [(lo + i + k) & 0xFF for i in range(0x100)]) for k in range(2)]
    if mode == "indy":
        return [(None, [lo]), (None, [(lo + 1) & 0xFF])]
    if MODE_LEN[mode] == 3:
        lo |= hi << 8
    return [(lo, _indexed(image, q, lo) if mode in INDEXED else [lo])]


def _handler_stores(image, written, pc):
    """The addresses the direct stores of the straight-line code at ``pc``
    (:func:`_straight`) name."""
    return {
        image[at[1]] | (image[at[2]] << 8 if len(at) > 2 else 0)
        for _, op, at in _straight(image, written, pc)
        if OPCODES[op][1] in _DIRECT and (is_store(op) or is_rmw(op))
    }


def _stores_of(kept, image, written, pc):
    """:func:`_handler_stores` of ``pc``, kept in ``kept`` (per image and ``written``)."""
    if pc not in kept:
        kept[pc] = frozenset(_handler_stores(image, written, pc))
    return kept[pc]


def _instruction_bytes(image, pcs):
    """The mask of the bytes of the instructions run at ``pcs``."""
    out = np.zeros(0x10000, bool)
    starts = np.unique(np.asarray(pcs, np.int64))
    sizes = np.array([MODE_LEN[OPCODES[image[q]][1]] for q in starts.tolist()], np.int64)
    for k in range(3):
        out[(starts + k)[k < sizes] & 0xFFFF] = True
    return out


def _left_alone(dom, image, mem, a):
    """Whether byte ``a`` is one the domain leaves alone and ``mem`` holds at its image value:
    fixed, no code, volatile, stack, table or object byte, none a song loads or play stores."""
    return not (
        dom.kind(a) != "fixed"
        or dom.volatile[a]
        or dom.code[a]
        or dom.loaded[a]
        or dom.written[a]
        or C.STACK.start <= a < C.STACK.stop
        or (dom.owned is not None and dom.owned[a])
        or mem[a] != image[a]
    )


def _free(dom, q, a):
    """Whether a store at ``q`` to ``a`` is one a run alone shows: its instruction no
    certified call runs nor play patches, its address no code, song data, dispatch table,
    object or table byte, nor one the song set loads (stack and volatile checked apart)."""
    return not (
        dom.code[q]
        or dom.written[q : q + 3].any()
        or dom.code[a]
        or dom.song[a]
        or dom.loaded[a]
        or (dom.pointers is not None and dom.pointers[a])
        or (dom.owned is not None and dom.owned[a])
    )


def _outside(stores, dom):
    """``stores`` (``[(pc, address)]``) outside play's stores and objects for reading: each
    store's instruction and address, and the address's domain kind."""
    return ", ".join(f"${q:04X} to ${a:04X} {dom.kind(a)}" for q, a in stores[:4]) + (
        ", ..." if len(stores) > 4 else ""
    )


def _selector_reads(src, cls, q, sites):
    """``{(pc, address)}``: per load at ``q`` in class ``cls``'s call of ``src``, the latest load
    before it by one of ``sites`` and the address it read."""
    pcs, store, addr = src.call(cls)
    loads = ~store
    reads = np.flatnonzero(np.isin(pcs, sites) & loads)
    prev = np.searchsorted(reads, np.flatnonzero((pcs == q) & loads)) - 1
    picked = reads[prev[prev >= 0]]
    return set(zip(pcs[picked].tolist(), addr[picked].tolist()))


def _chain(image, need):
    """The bytes the side's chain reads: its cell and operand value roots and the bytes its
    instructions read by name (:func:`_named_reads`)."""
    roots = {r.at for r in need.roots if r.kind in ("cell", "operand")}
    return roots | _named_reads(image, need.path)


def _named_reads(image, path):
    """The bytes the instructions of ``path`` read by name: an immediate operand, or the
    address a direct operand names."""
    out = set()
    for q in path:
        name, mode = OPCODES[image[q]]
        if mode == "imm":
            out.add((q + 1) & 0xFFFF)
        elif mode in _DIRECT and name not in STORE_MNEMONICS and name not in ("JMP", "JSR"):
            out.add(
                image[(q + 1) & 0xFFFF] | (image[(q + 2) & 0xFFFF] << 8 if mode == "abs" else 0)
            )
    return out


def _sites(mem, log, loads):
    """``{(pc, address)}``: per dispatch of the call through the table ``loads``
    (``(pc, base)``), the latest load before it, of no table, whose byte the call has not
    stored and holds the index the table load takes."""
    at, store, ea = access_fields(log)
    entry = np.frombuffer(mem, np.uint8, 0x10000)
    ok = (store == 0) & ~_stored_before(ea, store) & ~np.isin(at, [q for q, _ in loads])
    ok &= (ea < C.STACK.start) | (ea >= C.STACK.stop)
    q, base = loads[0]
    out = set()
    for p in np.flatnonzero((at == q) & (store == 0)).tolist():
        hit = np.flatnonzero(ok[:p] & (entry[ea[:p]] == (int(ea[p]) - base) & 0xFF))
        if hit.size:
            out.add((int(at[hit[-1]]), int(ea[hit[-1]])))
    return out


def _stored_before(ea, store):
    """Per access of a call, whether an earlier access of it stored its address."""
    pos = np.arange(ea.size)
    first = np.full(0x10000, ea.size, np.int64)
    np.minimum.at(first, ea[store == 1], pos[store == 1])
    return first[ea] < pos


def _native_need(need, ctx):
    """``need`` for the native search (:class:`~deity_informant_evidence.native.Need`), each load
    of a value
    root with the bases and indexes the song set reads it at."""
    roots, bases = [], {}
    for r in need.roots:
        kind, at, wrap = "stack", None, 0
        if r.kind in ("cell", "operand"):
            kind, at = "cell", r.at
        elif r.kind == "load":
            kind, at = "load", r.pc
            wrap = 0xFF if OPCODES[ctx.image[r.pc]][1] in ("zpx", "zpy") else 0xFFFF
            bases[r.pc] = sorted(ctx.bases.get(r.pc, ()))
        elif r.kind == "register":
            kind, at = "register", ROOT_REGS.get(r.at)
        roots.append((kind, at, wrap, "value" in r.uses, "address" in r.uses))
    return Need(roots, list(need.cubes or ()), need.relation, need.mask, bases)


def _search(search, sources, code, noted, clock):
    """``(run, facts)``: the first run ``search`` accepts from the situations of the
    ``sources`` it has not tried, else ``(None, None)``. Source by source and tier by tier,
    each situation's first change is tried before any's second: tiers 0 to 3 by the native
    search (docs/native.md), which gives each change whose call takes the side and returns,
    then :func:`_late`; then the changes held back (:func:`_recalled`). ``noted`` is what the
    steps this one goes on from rest on."""
    ctx, need, native = search.ctx, search.need, search.native
    fixed = K.constants(need, ctx.image, ctx.pc, *code)
    pcs, chain = sorted(_reach_pcs(ctx.image, need)), sorted(_chain(ctx.image, need))
    native.begin(ctx.engine, _native_need(need, ctx), ctx.values, ctx.bounds, noted)

    def turns():
        for k, src in enumerate(sources[search.sources :], search.sources + 1):
            search.enter(k)
            _enter(ctx, src)
            with clock("situations", search.time):
                still = None
                if fixed is not None:
                    still = fixed.reads.tolist(), K.settled(src, fixed).tobytes()
                regs = {loc: bytes(sorted(v)) for loc, v in ctx.entry_regs.items()}
                native.start(src.situations, pcs, chain, still, regs)
            yield src, LATE
        yield from _recalled(search, sources)

    for src, late in turns():
        got = _early(search, src, clock) or _late(search, src, clock, late)
        search.absorb()
        if got is not None:
            cls, changes, (state, after, facts) = got
            return Run(search.side, src.label, cls, after, changes, state), facts
    return None, None


def _recalled(search, sources):
    """``(source, tiers)`` per source of ``sources`` where ``search`` held changes back, those
    made the next the native search gives, while the side would end ``unread``; then only their
    arguments are left to try. :data:`HELD` is spent where one was not held and the side would
    still end so."""
    while search.ended()[0] == "unread":
        k = search.native.recall()
        if k is None:
            if search.native.overheld:
                search.spent.add("HELD")
            return
        search.enter(search.sources)
        yield sources[k], ("arguments",)


def _enter(ctx, src):
    """Add the values ``src``'s calls are entered with to the context's."""
    for loc, v in src.regs.items():
        ctx.entry_regs.setdefault(loc, set()).update(v)


def _early(search, src, clock):
    """``(cls, changes, accepted)``: the first of the native search's changes that ``search``
    accepts, else None."""
    while True:
        with clock("candidates", search.time):
            got = search.native.next(search.ctx.engine, search.keeps())
        if got is None:
            return None
        accepted = search.accept(src, *got, clock)
        if accepted is not None:
            return *got, accepted


def _late(search, src, clock, names):
    """As :func:`_early` for the tiers after the native search's: 4, selector bytes of a
    resolved dispatch to a handler storing a byte the side's chain reads
    (:meth:`_Search.selected`), at the situations searched and those of
    :meth:`_Search.seeded`; 5, an earlier candidate's misread index set by its argument
    (:meth:`_Search.arguments`). ``names`` are those of :data:`LATE` to try."""
    with clock("situations", search.time):
        calls = list(dict.fromkeys(search.native.calls + search.seeded(src)))
    seen = set()
    for tier, name in enumerate(LATE, 4):
        if name not in names:
            continue
        tries = []
        if name == "arguments":
            search.unkept()
        for cls in calls:
            with clock("candidates", search.time):
                got = [(cls, c) for c in getattr(search, name)(src, cls)]
                fresh = [c for c in got if c not in seen and not search.native.tried(*c)]
            tries.append(fresh)
            seen.update(got)
            search.proposed[tier] = search.proposed.get(tier, 0) + len(fresh)
        for rank in range(max(map(len, tries), default=0)):
            for cls, changes in (t[rank] for t in tries if rank < len(t)):
                accepted = search.attempt(src, cls, changes, clock, screened=True)
                if accepted is not None:
                    return cls, changes, accepted
    return None


def _carry(search, closings, sources, clock):
    """``(run, facts, closing)``: the first run taking ``search``'s side from the changes
    of a closed side whose chain it ends a copy of (:func:`.synthcopies.copy_of`), mapped
    to the copy (:func:`.synthcopies.mapped`), each within its location's values, tried at
    each situation of the side's sources distinct on the side's needed bits and the changed
    locations; else ``(None, None, None)``. Each closing is tried once per side."""
    ctx = search.ctx
    for closing in closings:
        if closing.side in search.carried:
            continue
        search.carried.add(closing.side)
        copy = copy_of(ctx.image, closing, search.side)
        if copy is None:
            continue
        template = [(mapped(loc, *copy), m, v) for loc, m, v in closing.changed]
        locs = [loc for loc, _, _ in template]
        need = _native_need(search.need, ctx)
        pcs = sorted(_reach_pcs(ctx.image, search.need))
        for src in sources:
            _enter(ctx, src)
            with clock("situations", search.time):
                reach = src.situations.reaching(pcs, search.side[0])
                keys = src.situations.keys(need, reach)
            seen = set()
            for key, cls in zip(keys, reach):
                here = tuple(src.situations.peek(cls, locs))
                if (key, here) in seen:
                    continue
                seen.add((key, here))
                changes = search.carried_changes(template, src, cls)
                if changes is None:
                    continue
                got = search.attempt(src, cls, changes, clock)
                if got is not None:
                    state, after, facts = got
                    return Run(search.side, src.label, cls, after, changes, state), facts, closing
    return None, None, None


def _value(mem, regs, loc):
    if loc < REG:
        return mem[loc]
    if loc not in REGISTERS:
        return 0
    r, bit = REGISTERS[loc]
    v = regs["xyp".index(r)]
    return v if bit is None else v >> bit & 1


def _facts(pc, runs, synthetic):
    """The :class:`~deity_informant_evidence.facts.Facts` union of the synthetic states' facts, with
    no per-state facts and a record per run naming its state."""
    acc, slots, bases, cells, fetches = {}, {}, {}, {}, {}
    executed, edges, records = set(), set(), []
    for run, f in zip(runs, synthetic):
        acc, slots, bases = merge(acc, f.accesses), merge(slots, f.slots), merge(bases, f.bases)
        executed |= f.executed
        edges |= f.edges
        for into, got in ((cells, f.cells), (fetches, f.fetches)):
            for a, v in got.items():
                into[a] = tuple(sorted(set(into.get(a, ())) | set(v)))
        records.append(
            {
                "how": "synthetic",
                "side": list(run.side),
                "from": [str(run.source), run.call],
                "changed": [list(c) for c in run.changed],
                "ok": all(c["ok"] for c in f.certificates),
                "calls": sum(c["calls"] for c in f.certificates),
            }
        )
    return Facts(
        accesses=acc,
        executed=frozenset(executed),
        edges=frozenset(edges),
        proven={pc: "synthetic"} if runs else {},
        certificates=tuple(records),
        states=(),
        assumed=ASSUMED_SYNTHETIC,
        slots=slots,
        bases=bases,
        state_slots=(),
        state_bases=(),
        cells=cells,
        scratch=_scratch(synthetic),
        fetches=fetches,
    )


def _scratch(synthetic):
    """The bytes some call of ``synthetic`` holds scratch that each call holds scratch too
    or never loads (:func:`~deity_informant_evidence.facts.kept_scratch`)."""
    out = Facts(scratch=frozenset().union(*(f.scratch for f in synthetic)))
    for f in synthetic:
        out = Facts(scratch=kept_scratch(out, f))
    return out.scratch


def synth(
    states,
    pc,
    volatile,
    facts,
    *,
    objects=(),
    dispatch=(),
    tables=(),
    quiet=False,
    machine=None,
    verify=None,
):  # pylint: disable=too-many-arguments
    """The :class:`Synthesized` facts of entry ``pc`` for the frontier of ``facts``, the
    certified facts (:func:`deity_informant_evidence.planned.certify`) of the song set ``states``
    with
    ``volatile`` ranges, to a fixpoint: each accepted call's new code gives a new frontier.
    ``objects`` are the song set's memory objects (collections of addresses): a run may
    store anywhere in one play stores into; ``dispatch`` the supplied dispatch tables give
    the patched transfers' targets, the entries a run may read; ``tables`` each load's table
    bytes, the song data among them a run may read there (docs/synth.md, *Objects and
    dispatch tables*)."""
    if facts.banks is not None or machine is not None:
        if machine is None:
            raise ValueError("mapped synthesis requires the certificate's machine")
        return banksynth.solve(states, pc, tuple(volatile), facts, machine, verify, quiet)
    clock = _Clock()
    mems = [memory(s) for s in states]
    image = mems[0]
    with clock("situations"):
        sources = [
            _source(getattr(s, "label", i), m, pc, c, volatile)
            for i, (s, m, c) in enumerate(zip(states, mems, facts.certificates))
        ]
    bases = {}
    for (q, store, _), pairs in facts.bases.items():
        if not store:
            bases.setdefault(q, set()).update(pairs)
    for q, (base, entries) in dispatched(dispatch)[1].items():
        bases.setdefault(q, set()).update((base, i) for i in entries)
    played, rounds, memo = frozenset(), 0, M.Memo()
    engine = Engine(pc, MAX_CYCLES)
    while True:
        with clock("frontier"):
            dom = domain(
                states,
                facts,
                volatile,
                pc,
                objects,
                dispatch,
                tables,
                played,
                memo.solved,
                memo.proofs,
            )
        memo.begin(dom)
        engine.vary(memo.variable.tobytes())
        done, runs, synthetic, more, explained, held = _rounds(
            _Context(
                image,
                pc,
                tuple(volatile),
                dom,
                {},
                dom.native(),
                dom.bounds(image, bases),
                engine,
                bases,
                tuple(dispatch),
                memo.runs,
                memo.handlers,
            ),
            facts,
            mems,
            list(sources),
            clock,
            quiet,
            memo,
        )
        rounds += more
        stores = frozenset().union(*map(_stored, synthetic)) - played
        song = frozenset(a for a in stores if _varied_unstored(dom, a))
        if not song:
            break
        played |= song
    return Synthesized(
        _facts(pc, runs, synthetic),
        tuple(done[k] for k in sorted(done)),
        tuple(runs),
        rounds,
        facts,
        {k: round(v, 3) for k, v in clock.total.items()},
        tuple((lo, hi) for lo, hi in volatile),
        Evidence(bytes(image), pc, held, dom.init, dom.song.tobytes(), explained),
    )


def _varied_unstored(dom, a):
    """Whether byte ``a``, which an accepted run stores, is one no certified call stores that
    the domain varies: song data, or a byte of an object play stores into."""
    return bool(dom.song[a]) or (a in dom.held and not dom.written[a])


def _rounds(
    ctx, facts, mems, sources, clock, quiet, memo=None
):  # pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments
    """Synth's rounds over the domain ``ctx.dom`` to a fixpoint: ``(done, runs, synthetic,
    rounds, explained, held)``, each side's :class:`Side`, the accepted runs, their facts, the
    rounds, each side not closed's :func:`~deity_informant_evidence.synthexplain.record` and the
    stored bits.
    """
    image, pc, volatile, dom = mems[0], ctx.pc, ctx.volatile, ctx.dom
    done, runs, synthetic, searches, rounds = {}, [], [], {}, 0
    explained, memo = {}, memo or _fresh(dom)
    variable = memo.variable
    closings = []
    held, held_for = {**dom.held, **(dom.kept or {})}, 0
    joined = J.Joined(facts, image)
    while True:
        rounds += 1
        with clock("frontier"):
            joined.add(synthetic)
            fetches = joined.fetches
            args = proof_args(mems, joined, volatile, dom.stored | set(dom.kept or ()), dom.fixed)
            if len(synthetic) != held_for:
                held = J.held(joined, pc, args, held, dom.targets, memo)
                held_for = len(synthetic)
            sides = FR.frontier(image, joined.executed, joined.edges, fetches, dom.targets)
            todo = [f for f in sides if f[:2] not in done or done[f[:2]].outcome in OUTCOMES[2:]]
            proof = J.unreachable(joined, pc, args, held, todo, dom.targets, memo)
        added, into = 0, K.preceding(joined.edges)
        varying = variable.copy()
        varying[list(fetches)] = True
        sides_bar = tqdm(todo, desc=f"synth round {rounds}", unit="side", disable=quiet)
        for f in sides_bar:
            key = (f.branch, f.target)
            sides_bar.set_postfix_str(f"${f.branch:04X}->${f.target:04X}")
            if key in joined.edges:
                continue
            search = searches.setdefault(key, _Search(key, None, ctx))
            with clock("need", search.time):
                ran, edges, fetched = joined.needing(f)
                search.need = memo.need(
                    (f[:3], ran, edges, tuple(fetched.items())),
                    lambda f=f, at=(ran, edges): _need(image, *at, f, fetches, memo.covers),
                )
            if key in proof:
                done[key] = Side(*key, "unreachable", proof[key], {}, {})
                explained[key] = synthexplain.record(
                    search, "unreachable", proof[key], image, _chain(image, search.need)
                )
                continue
            search, (run, got, closing) = _step(
                search, (closings, sources, ctx, (into, varying)), memo, clock
            )
            searches[key] = search
            if run is None:
                done[key] = Side(
                    *key,
                    *search.ended(),
                    dict(search.tried),
                    dict(search.time),
                    tuple(sorted(search.spent)),
                )
                explained[key] = synthexplain.record(
                    search, *done[key][2:4], image, _chain(image, search.need)
                )
                continue
            kinds = tuple(
                "register" if loc in REGISTERS else ctx.dom.kind(loc) for loc, _, _ in run.changed
            )
            run = run._replace(
                facts=got,
                round=rounds,
                kinds=kinds,
                admitted=search.admitted,
                overreads=search.overreads,
            )
            runs.append(run)
            synthetic.append(got)
            K.preceding(got.edges, into)
            closings.append(Closing(key, search.need.path, run.changed))
            added += 1
            why = closed_why(run)
            if closing is not None:
                why += f", carried from ${closing.side[0]:04X}->${closing.side[1]:04X}"
            done[key] = Side(*key, "closed", why, dict(search.tried), dict(search.time))
            explained.pop(key, None)
            state = run.state, run.regs
            sources.append(_entered(("synthetic", len(runs) - 1), [state], pc, state))
            for other in sides:
                okey = (other.branch, other.target)
                if okey != key and okey in got.edges and okey not in joined.edges:
                    joined.take({okey})
                    done[okey] = Side(
                        *okey, "closed", f"by the run closing ${f.branch:04X}", {}, {}
                    )
                    explained.pop(okey, None)
        if not added:
            break
    return done, runs, synthetic, rounds, explained, held


def _fresh(dom):
    memo = M.Memo()
    memo.begin(dom)
    return memo


def _step(search, at, memo, clock):
    """``(search, (run, facts, closing))``: ``search``'s side carried (:func:`_carry`) else
    searched (:func:`_search`) from ``at`` (the closings, sources, context and the
    :func:`.synthconstant.preceding` code with the bytes that vary in it), or the step an
    earlier pass took where :class:`.synthmemo.Memo` finds nothing it read changed, searched
    on over the sources it had not seen."""
    closings, sources, ctx, code = at
    copies = tuple(
        c
        for c in closings
        if memo.copy((c, search.side), lambda c=c: copy_of(ctx.image, c, search.side) is not None)
    )
    inputs = (search.need, copies, M.frozen(ctx.entry_regs))
    sigs = tuple(s.signature for s in sources)
    step, more = memo.reuse(
        search.side,
        inputs,
        sigs,
        lambda n: n.stale(ctx.engine, ctx.values, ctx.bounds, search.side[0]),
    )
    asked, noted, start = {}, None, search.sources
    if step is not None:
        search = M.snapshot(step.after)
        search.ctx = ctx
        ctx.entry_regs.clear()
        ctx.entry_regs.update({k: set(v) for k, v in step.regs.items()})
        if not more:
            return search, step.found
        asked.update(step.asked)
        noted, start = step.noted, step.start
    search.ctx = ctx._replace(dom=M.Watched(ctx.dom, asked))
    run = got = closing = None
    if not more:
        run, got, closing = _carry(search, closings, sources, clock)
    if run is None:
        run, got = _search(search, sources, code, noted, clock)
        noted = search.native.noted()
    search.ctx = ctx
    regs = {k: frozenset(v) for k, v in ctx.entry_regs.items()}
    memo.keep(
        search.side,
        M.Step(
            inputs,
            start,
            sigs[start : search.sources],
            run is not None,
            sigs if copies else None,
            asked,
            noted,
            (run, got, closing),
            M.snapshot(search),
            regs,
        ),
    )
    return search, (run, got, closing)


def report(got):
    """JSON-ready: the counts per outcome, the seconds per phase, and each side with its
    outcome, reason, tries, bounds spent and seconds per phase."""
    counts = dict.fromkeys(OUTCOMES, 0)
    for s in got.sides:
        counts[s.outcome] += 1
    return {
        "rounds": got.rounds,
        "counts": counts,
        "time": got.time,
        "runs": len(got.runs),
        "sides": [
            {
                "branch": f"${s.branch:04X}",
                "target": f"${s.target:04X}",
                "outcome": s.outcome,
                "why": s.why,
                "tried": s.tried,
                "spent": list(s.spent),
                "time": {k: round(v, 3) for k, v in s.time.items()},
            }
            for s in got.sides
        ],
    }


def explain(synthesized, pc, target):
    """The :class:`~deity_informant_evidence.synthexplain.Explanation` of the frontier side from
    branch
    ``pc`` to ``target`` of ``synthesized``: why it ends as it does, its condition's operands
    with their domains and stores, and the certificates' call scope."""
    if synthesized.song.banks is not None:
        return synthesized.evidence.records[pc, target]
    return synthexplain.explain(synthesized, pc, target, _all(synthesized.song, synthesized.facts))
