"""Calls of a repeatedly called routine on the native core: a :class:`Calls` census runs on as
more calls are asked for, and :func:`bit_facts` reads a learner result's bit sites and
dependences."""

import numpy as np
from deity_informant_analysis.flow.semantics import REGISTERS
from jennings.devices.mpu6502 import NativeMPU
from jennings.memory import NativeMemory
from tqdm import tqdm

from deity_informant_evidence.native import CONST, MPU, REG, Census, mpu_of

__all__ = [
    "STACK",
    "ACCESSES",
    "location",
    "machine",
    "registers",
    "Calls",
    "drive",
    "bit_facts",
    "through",
]

STACK = range(0x100, 0x200)
MAX_CYCLES = 1_000_000
CHUNK = 4096
#: A census access's kind, by its number in ``pc << 19 | kind << 16 | address``.
ACCESSES = ("load", "stack load", "store", "stack store", "read", "write")


def location(loc):
    """``loc`` as text: ``$hhhh`` for an address, the register name for :data:`REG` + index,
    ``#$hhhh`` for :data:`CONST` + pc, a constant loaded at ``pc``."""
    if loc >= CONST:
        return "#$%04X" % (loc - CONST)
    return REGISTERS.get(loc - REG, "r%d" % (loc - REG)) if loc >= REG else "$%04X" % loc


def machine(state):
    """An :class:`~deity_informant_evidence.native.MPU` on a flat copy of ``state``: an MPU (RAM and
    registers) or a whole RAM (bytes-like or :class:`NativeMemory`)."""
    mpu = isinstance(state, (NativeMPU, MPU))
    ram = bytes(state.memory if mpu else state)
    if len(ram) != 0x10000:
        raise ValueError("state holds 64 KiB of RAM")
    m = mpu_of(NativeMemory(ram))
    if mpu:
        m.a, m.x, m.y, m.sp, m.p = state.a, state.x, state.y, state.sp, state.p
    return m


def registers(m):
    """``(a, x, y, sp, p)`` of MPU ``m``, as the native runs take them."""
    return m.a, m.x, m.y, m.sp, m.p


def drive(run, calls, desc, update=None):
    """``run(n)`` over ``calls`` calls in chunks of at most :data:`CHUNK`, each returning how
    its last call stopped; raises :class:`RuntimeError` where that is not ``"sp"`` (its RTS).

    Progress is a bar named ``desc``, or ``update(n)`` after each chunk where given."""

    def chunks(update):
        done = 0
        while done < calls:
            n = min(CHUNK, calls - done)
            stop = run(n)
            if stop != "sp":
                raise RuntimeError("a call after %d ended at %r, not its RTS" % (done, stop))
            done += n
            update(n)

    if update is not None:
        chunks(update)
        return
    with tqdm(
        total=calls, desc=desc, unit="call", disable=calls <= CHUNK, mininterval=1
    ) as progress:
        chunks(progress.update)


class Calls:
    """The calls of ``pc`` with ``A = acc`` from ``state`` (see :func:`machine`), ``remap``
    applied: a census recording ``cells`` that runs on as more calls are asked for."""

    # pylint: disable-next=too-many-arguments
    def __init__(self, state, pc, cells=(), *, acc=0, max_cycles=MAX_CYCLES, remap=None):
        self.state, self.pc, self.cells = state, pc, tuple(cells)
        self.kw = {"acc": acc, "max_cycles": max_cycles, "remap": remap}
        self.census, self.machine = Census(list(self.cells)), machine(state)
        self.failed = None

    @property
    def calls(self):
        """The calls run."""
        return self.census.calls

    def run(self, calls):
        """These calls run on to ``calls``; raises where a call fails, the
        census then holding it as its last, and on any call asked for after it."""
        if self.failed is not None and calls > self.calls:
            raise self.failed
        m, kw = self.machine, self.kw
        try:
            drive(
                lambda n: m.census(
                    self.census, self.pc, kw["acc"], kw["max_cycles"], n, kw["remap"]
                ),
                calls - self.calls,
                "census",
            )
        except RuntimeError as e:
            self.failed = e
            raise
        return self

    def rows(self, calls=None, cells=None):
        """uint8 ``[calls, len(cells)]``: the ``cells`` (of these calls' cells; all where None)
        at the entry of each of the first ``calls`` calls run (all where None), by column."""
        rows = _rows(self.census, self.cells)[:calls]
        if cells is None or tuple(cells) == self.cells:
            return rows
        col = {c: i for i, c in enumerate(self.cells)}
        return rows[:, [col[c] for c in cells]]

    def seen(self, name, calls):
        """``(items, at)``: the items of :meth:`~deity_informant_evidence.native.Census.firsts`
        ``name`` first seen in the first ``calls`` calls, in order of first sight, and the call
        each was first seen in."""
        items, at = self.census.firsts()[name]
        at = np.frombuffer(at, np.uint32)
        n = int(np.searchsorted(at, calls))
        dtype = np.uint64 if name in ("edges", "accesses") else np.uint16
        return np.frombuffer(items, dtype)[:n], at[:n]


def _rows(cen, cells):
    """The census' rows of its ``cells`` as uint8 ``[calls, len(cells)]``, by column."""
    return np.frombuffer(cen.columns(), np.uint8).reshape(len(cells), cen.calls).T


def bit_facts(got):
    """``(sites, deps)`` of a bit-tracking ``Learner`` result ``got``: ``{loc: bits}`` some
    address or control site depends on, and ``{dst: [(src, rows)]}`` its end-of-call values'
    8x8 bit rows."""
    s = np.frombuffer(got.get("bit_sites", b""), np.uint64).astype(np.int64)
    s = s[(s >> 26) & 3 != 3]
    sites = {}
    for loc, bits in zip(((s >> 8) & 0x3FFFF).tolist(), (s & 0xFF).tolist()):
        sites[loc] = sites.get(loc, 0) | bits
    keys = np.frombuffer(got.get("bit_deps", b""), np.uint64).astype(np.int64)
    rows = np.frombuffer(got.get("bit_rows", b""), np.uint64)
    deps = {}
    for dst, src, m in zip((keys >> 32).tolist(), (keys & 0xFFFFFFFF).tolist(), rows.tolist()):
        deps.setdefault(dst, []).append((src, m))
    return sites, deps


def through(rows, bits):
    """The source bits 8x8 bit ``rows`` take ``bits`` of their destination from."""
    out = 0
    for i in range(8):
        if bits >> i & 1:
            out |= rows >> (8 * i) & 0xFF
    return out
