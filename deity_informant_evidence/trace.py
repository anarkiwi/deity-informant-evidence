"""The run facts of a host-driven program, from the jennings native core (docs/trace.md).

:func:`collect` runs a host-supplied driver twice over a copy of an entry-state image: a traced
pass for instruction starts and ``(pc, next pc)`` transfers, then a second pass for the
values stored to each address and the instructions whose accesses other than pushes and pulls
reach page 1. Heights are SP at an instruction's start minus SP at its call's entry. With
``ea=True`` the second pass also records each memory instruction's effective addresses
(:class:`EA`) as strided intervals, a fixed size per instruction however long the run.
"""

from __future__ import annotations

import weakref
from collections import defaultdict

import numpy as np
from deity_informant_6502.isa import OPCODES, is_memory
from deity_informant_analysis.strided import Strided, fold
from jennings.devices.mpu6502 import NativeMPU
from jennings.memory import NativeMemory
from tqdm import tqdm

from deity_informant_evidence.core.observation import Facts
from deity_informant_evidence.layout import N_ACC, edge_key

__all__ = ["EA", "Facts", "Session", "collect"]


#: Effective-address modes of :class:`EA`, by code.
MODES = ("zp", "abs", "zpx", "zpy", "absx", "absy", "indx", "indy")
_MODE = np.full(256, -1, np.int64)
for _op, (_, _md) in OPCODES.items():
    if _md in MODES and is_memory(_op):
        _MODE[_op] = MODES.index(_md)
_K = np.where(_MODE >= 0, N_ACC, 1)


class EA:
    """Effective-address evidence per executed ``(pc, opcode)``: the data addresses
    (``addr``), and for indexed and indirect modes the ``index`` register's values, the
    ``base`` (an indexed operand, or the zero-page pointer's address) and for indirect modes
    the pointer values ``ptr``, each a :class:`~deity_informant_analysis.strided.Strided`."""

    LIMIT = 1 << 16

    def __init__(self):
        self.buf = []
        self.n = defaultdict(int)
        self.si = {f: {} for f in ("addr", "index", "base", "ptr")}

    def fold(self):
        """Fold the buffered accesses ``(pc, address, x, y, opcode)`` into the intervals."""
        if not self.buf:
            return
        pc, ad, x, y, op = np.array(self.buf, np.int64).T
        self.buf.clear()
        keep = _MODE[op] >= 0
        pc, ad, x, y, op = pc[keep], ad[keep], x[keep], y[keep], op[keep]
        key = pc << 8 | op
        run = np.r_[True, key[1:] != key[:-1]]
        starts = np.flatnonzero(run)
        pos = np.arange(len(key)) - starts[np.cumsum(run) - 1]
        first = np.flatnonzero(pos % _K[op] == 0)
        key, md, loc, x, y = key[first], _MODE[op[first]], ad[first], x[first], y[first]
        ea = ad[first + np.where(md >= 6, 2, 0)]
        idx = np.where(md % 2 == 0, x, y)
        base = np.select(
            [md < 2, md < 4, md < 6, md == 6],
            [ea, (ea - idx) & 0xFF, (ea - idx) & 0xFFFF, (loc - x) & 0xFF],
            loc,
        )
        ptr = np.where(md == 7, (ea - y) & 0xFFFF, ea)
        k, c = np.unique(key, return_counts=True)
        for a, b in zip(k.tolist(), c.tolist()):
            self.n[a] += b
        m = md >= 2
        fold(self.si["addr"], key, ea)
        fold(self.si["base"], key[m], base[m])
        fold(self.si["index"], key[m], idx[m])
        m = md >= 6
        fold(self.si["ptr"], key[m], ptr[m])

    def records(self):
        """``{pc: {opcode: {"mode", "n", "addr", ...}}}``, intervals as ``Strided.to_list``."""
        self.fold()
        out = defaultdict(dict)
        for key, n in sorted(self.n.items()):
            r = {"mode": MODES[_MODE[key & 0xFF]], "n": n}
            r |= {f: v[key].to_list() for f, v in self.si.items() if key in v}
            out[key >> 8][key & 0xFF] = r
        return dict(out)

    @staticmethod
    def strided(record, f):
        """Field ``f`` of a record as a :class:`~deity_informant_analysis.strided.Strided` (or
        None)."""
        return Strided.from_list(record[f]) if f in record else None


class Session:
    """A native core over a copy of the image; ``call(pc, a)`` is ``run_to_rts``."""

    def __init__(self, image, max_cycles, traced, pbar, ea=None):
        self.ea = ea
        self.mem = NativeMemory(bytes(image))
        self.mpu = NativeMPU(memory=self.mem)
        self.max_cycles = max_cycles
        self.traces = [] if traced else None
        self.keys = np.zeros(1 << 25, bool)
        self.edges = np.zeros(0, np.uint32)
        self.pending = 0
        self._bar = pbar
        self.entry_sp = defaultdict(set)

    def call(self, pc, a=0):
        if self.traces is None:
            self.mpu.run_to_rts(pc, a, self.max_cycles)
        else:
            sp0 = (self.mpu.sp - 2) & 0xFF
            self.entry_sp[pc].add(sp0)
            pcs, _, regs = self.mpu._core.run_to_rts_traced(pc, a, self.max_cycles, True)
            self.traces.append((pcs, regs[3], sp0))
            self.pending += len(regs[3])
            if self.pending > 1 << 20:
                self.fold()
        if self.ea is not None and len(self.ea.buf) > EA.LIMIT:
            self.ea.fold()
        if self._bar is not None:
            self._bar.update()

    def fold(self):
        """``(height keys, edges)``: the unique ``pc << 9 | height + 256`` and
        ``pc << 16 | next`` over every traced call so far."""
        if self.traces:
            pcs, sps, sp0 = zip(*self.traces)
            n = np.fromiter(map(len, sps), np.int64, len(sps))
            first = (np.cumsum(n) - n)[n > 0]
            pc = np.frombuffer(b"".join(pcs), np.uint16).astype(np.int32)
            sp = np.frombuffer(b"".join(sps), np.uint8).astype(np.int32)
            h = np.empty_like(sp)
            h[1:] = sp[:-1]
            h -= np.repeat(np.array(sp0, np.int32), n)
            h[first] = 0
            p32 = pc.astype(np.uint32)
            edges = edge_key(p32[:-1], p32[1:])
            keep = np.ones(len(edges), bool)
            keep[first[1:] - 1] = False
            self.keys[(pc << 9) | (h + 0x100)] = True
            self.edges = np.unique(np.concatenate((self.edges, edges[keep])))
            self.traces, self.pending = [], 0
        return np.flatnonzero(self.keys), self.edges


def heights_of(keys):
    """``{pc: heights}`` ascending of the height keys :meth:`Session.fold` gives."""
    out = defaultdict(list)
    for k, v in zip((keys >> 9).tolist(), ((keys & 0x1FF) - 0x100).tolist()):
        out[k].append(v)
    return dict(out)


def collect(image, driver, max_cycles=10_000_000, progress=False, total=None, ea=False):
    """Facts from running ``driver(session)`` twice on the full memory ``image``.

    ``progress`` shows calls per pass (``total`` per pass, if known); ``ea`` records
    effective-address evidence (:class:`EA`) in the second pass.
    """
    pbar = tqdm(total=total, desc="facts trace", unit="call") if progress else None
    s = traced = Session(image, max_cycles, True, pbar)
    driver(s)
    if pbar is not None:
        pbar.close()
    ph, edges = s.fold()
    starts = np.unique(ph >> 9)
    heights = heights_of(ph)
    writes = defaultdict(set)
    page1 = {}

    pbar = tqdm(total=total, desc="facts writes", unit="call") if progress else None
    s = Session(image, max_cycles, False, pbar, EA() if ea else None)
    mpu = weakref.proxy(s.mpu)

    def on_page1(a):
        lo, hi = page1.get(mpu.pc, (a, a))
        page1[mpu.pc] = (min(lo, a), max(hi, a))

    def on_write(a, v):
        if 0x100 <= a < 0x200:
            on_page1(a)
        writes[a].add(v)

    if ea:
        core, mem, rec = s.mpu._core, s.mem, s.ea.buf.append

        def on_ea(a):
            if 0x100 <= a < 0x200:
                on_page1(a)
            pc = core.pc
            rec((pc, a, core.x, core.y, mem[pc]))

        def on_ea_write(a, v):
            on_ea(a)
            writes[a].add(v)

        s.mem.observe_data_access(on_read=on_ea, on_write=on_ea_write)
    else:
        s.mem.observe_data_access(
            on_read=on_page1,
            on_write=on_write,
            reads=range(0x100, 0x200),
        )
    try:
        driver(s)
    finally:
        s.mem.observe_data_access()
    if pbar is not None:
        pbar.close()
    return Facts(
        starts=starts.tolist(),
        edges=[(int(e >> 16), int(e & 0xFFFF)) for e in edges],
        writes={a: sorted(v) for a, v in sorted(writes.items())},
        page1={p: list(r) for p, r in sorted(page1.items())},
        heights=heights,
        entry_sp={a: sorted(v) for a, v in traced.entry_sp.items()},
        ea=s.ea.records() if ea else {},
    )
