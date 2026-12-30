"""Exact repeated-call certificates over port-selected memory windows."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from tqdm import tqdm

# pylint: disable-next=no-name-in-module
from deity_informant_6502._execution import (
    BankViews,
    bank_decided,
    bank_orbit,
)

from deity_informant_evidence.core.banks import grouped, join, omitted
from deity_informant_evidence import components, facts, observe
from deity_informant_evidence import trace as traces

__all__ = [
    "ANY",
    "Map",
    "grouped",
    "join",
    "omitted",
    "measure",
    "certify",
    "Measurement",
    "part",
    "window",
    "below",
    "loaded",
    "identity",
    "trace",
]

#: The addresses whose data loads a count of calls may take as inputs (docs/facts.md#inputs).
ANY = ((0, 0x10000),)


@dataclass(frozen=True)
class Map:
    """ROM bytes and device window lengths by (effective bank, start address)."""

    roms: dict = field(default_factory=dict)
    io: dict = field(default_factory=dict)
    pull: int = 0x1F
    cut: int | None = None

    @cached_property
    def views(self):
        """What each address reaches in each bank, as the native runs take it."""
        return BankViews(self.roms, self.io)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "views"}


def _orbit(
    state,
    pc,
    volatile,
    machine,
    limit,
    count,
    lift=False,
    *,
    max_cycles=facts.MAX_CYCLES,
    trace_calls=None,
    inputs=(),
):
    m = components.machine(state)
    try:
        return (m.sp - 2) & 255, bank_orbit(
            bytes(m.memory),
            components.registers(m),
            machine.pull,
            pc,
            machine.views,
            volatile,
            max_cycles,
            limit if count is None else count,
            count is None,
            lift,
            machine.cut if trace_calls is None else None,
            trace_calls,
            list(inputs),
        )
    except RuntimeError as exc:
        raise facts.Unproven(f"entry ${pc:04X}: {exc}") from exc


def _open(state, pc, volatile, machine, calls):
    """Which ``[store][bank][address]`` may hold any byte (bool): the loads of a device or of
    ``volatile`` RAM, and what a value depending on one is stored to and loaded from;
    :class:`~deity_informant_evidence.facts.Unproven` where one decides an address, transfer or
    mapping.
    """
    m = components.machine(state)
    sites, carried, sent = bank_decided(
        bytes(m.memory),
        components.registers(m),
        machine.pull,
        pc,
        machine.views,
        volatile,
        facts.MAX_CYCLES,
        calls,
    )
    observe.undecided(pc, sites)
    held = np.zeros((2, 8, 0x10000), bool)
    held[:, :, carried] = True
    for lo, hi in volatile:
        held[0, :, lo:hi] = True
    for (bank, lo), rom in machine.roms.items():
        held[0, bank, lo : lo + len(rom)] = False
    device = np.zeros(0x10000, bool)
    device[sent] = True
    for (bank, lo), n in machine.io.items():
        held[0, bank, lo : lo + n] = True
        held[1, bank, lo : lo + n] = device[lo : lo + n]
    return held


def _widened(rows, keep):
    """``rows`` ending in a byte, with every byte for those ``keep`` accepts."""
    keys = {row[:-1] for row in rows if keep(*row[:-1])}
    return rows | {(*key, v) for key in keys for v in observe.EVERY}


def trace(state, pc, machine, volatile=(), limit=facts.LIMIT):
    """Certify a repeated entry and return the banked lifter's trace fields."""
    sp, result = _orbit(state, pc, list(volatile), machine, limit, None, lift=True)
    _, _, _, banks, edges, accesses, _, heights, ports, writes, *_ = result
    page = grouped((q, a) for q, _, _, a in accesses if 0x100 <= a < 0x200)

    def values(rows):
        return {key: sorted(v) for key, v in grouped(rows).items()}

    return traces.Facts(
        starts=sorted(grouped(banks)),
        edges=sorted(edges),
        heights=values(heights),
        banks=values(banks),
        writes=values(writes),
        entry_port={pc: sorted(map(list, ports))},
        entry_sp={pc: [sp]},
        page1={q: [min(v), max(v)] for q, v in page.items()},
    )


def identity(state, pc, machine, volatile):
    """Identity of the entry, registers, RAM, mapping and independent volatile spans."""
    m = components.machine(state)
    image = hashlib.sha256(bytes(m.memory))
    image.update(bytes((m.x, m.y, m.sp, m.p, machine.pull)))
    image.update(repr((pc, sorted(map(tuple, volatile)), sorted(machine.io.items()))).encode())
    for key, rom in sorted(machine.roms.items()):
        image.update(repr((key, len(rom))).encode())
        image.update(bytes(rom))
    return image.hexdigest()


def window(windows, bank, addr):
    """Whether a banked address is in one of the map's ROM or device windows."""
    return any(
        b == bank and lo <= addr < lo + (n if isinstance(n, int) else len(n))
        for (b, lo), n in windows.items()
    )


def below(machine, volatile, bank, addr):
    """Whether a load of a banked address takes the byte of RAM last stored there."""
    return not (
        window(machine.roms, bank, addr)
        or window(machine.io, bank, addr)
        or any(lo <= addr < hi for lo, hi in volatile)
    )


def loaded(found, machine, volatile):
    """The spans of the addresses mapped facts ``found`` load inputs at: a device's, or RAM's
    in ``volatile``."""
    at = {
        a
        for (_, store, bank), ea in found.bank_accesses.items()
        for a in ea
        if not store and not window(machine.roms, bank, a) and not below(machine, volatile, bank, a)
    }
    return [(a, a + 1) for a in sorted(at)]


def _operands(rows):
    """The bus byte and indexed pair at each mapped operand and effective address."""
    values, bases = set(), set()
    for pc, store, bank, slot, addr, v, op, base in rows:
        key = (pc, store, bank, slot, addr)
        values.add((*key, v))
        if facts.INDEXES[op] and (facts.N_ACC[op] < 3 or slot >= 2):
            index = addr if facts.POINTS_X[op] else (addr - base) & int(facts.WRAP[op])
            bases.add((*key, base, index))
    return values, bases


def _pairs(bases):
    out = defaultdict(set)
    for *key, base, index in bases:
        out[tuple(key)].add((base, index))
    return {k: frozenset(v) for k, v in out.items()}


def part(state, pc, volatile, machine, limit, count, inputs=ANY, side=None):
    """One banked start state's certificate including its exact mapped provenance; ``inputs``
    the spans whose loads may be a device's, over a ``count`` of calls. None where no call takes
    the edge ``side``, if given."""
    inputs = () if count is None else inputs
    _, result = _orbit(state, pc, volatile, machine, limit, count, inputs=inputs)
    n, repeat, parts, banks, edges, _, fetches, *_, (_, rows, jumps, asked) = result
    held = _open(state, pc, volatile, machine, n) if asked else None
    if side is not None and side not in edges:
        return None
    values, bases = _operands(rows)
    if held is not None:
        values = _widened(values, lambda q, w, b, i, a: held[int(w), b, a])
        fetches = _widened(fetches, lambda a, b: held[0, b, a])
    at = {(q, w, b, a) for q, w, b, _, a, _ in values}
    proof = {"entry": pc, "method": "banked", "calls": n, "repeat": repeat}
    if parts is not None:
        proof.update(method="banked-composed", cut=machine.cut, repeats=list(parts))
    acc = grouped((q, w, a) for q, w, _, a in at)
    fetched = grouped((addr, value) for addr, _, value in fetches)
    proof["form"] = "banked"
    proof["start"] = identity(state, pc, machine, volatile)
    proof["own"] = {
        "edges": sorted(edges),
        "fetches": {a: sorted(v) for a, v in fetched.items()},
        "cells": {},
        "live": [],
        "dead": [],
        "bank_pc": sorted(banks),
        "bank_access": sorted(at),
        "bank_fetch": sorted(fetches),
        "bank_value": sorted(values),
        "bank_base": sorted(bases),
        "bank_jump": sorted(jumps),
    }
    return facts.Facts(
        fetches={a: tuple(sorted(v)) for a, v in fetched.items()},
        outputs=frozenset((b, a) for _, w, b, a in at if w and window(machine.io, b, a)),
        accesses=acc,
        states=(acc,),
        edges=frozenset(edges),
        executed=frozenset(q for q, _ in banks),
        proven={pc: "certificate"},
        certificates=(proof,),
        banks=grouped(banks),
        bank_accesses=grouped(at),
        bank_fetches=grouped(fetches),
        bank_values=grouped(values),
        bank_bases=_pairs(bases),
        bank_jumps=grouped(jumps),
    )


def certify(states, pc, volatile, machine, limit, calls):
    """Join exact orbits or finite prefixes, preserving bank-specific observations."""
    states = list(states)
    counts = [calls] * len(states) if calls is None or isinstance(calls, int) else list(calls)
    if len(states) != len(counts) or not states:
        raise ValueError("expected one count per start and at least one start")
    volatile = list(volatile)
    return facts.joined(
        part(state, pc, volatile, machine, limit, count)
        for state, count in tqdm(
            zip(states, counts), total=len(states), desc="banked", unit="state"
        )
    )


@dataclass(frozen=True)
class Measurement:
    """A whole-state orbit or prefix and its ordered data accesses per traced call."""

    calls: int
    repeat: int | None
    cycles: int
    accesses: dict
    fetches: dict
    starts: frozenset
    logs: list


def measure(state, pc, machine, limit, max_cycles=facts.MAX_CYCLES, trace_calls=0):
    """Run up to ``limit`` calls, stopping at a repeat. ``calls`` counts completed
    calls. ``repeat`` names the earlier call index, or None at an open prefix.
    Keep the first ``trace_calls`` logs as ``pc << 17 | store << 16 | addr`` keys."""
    _, result = _orbit(
        state, pc, (), machine, limit, None, max_cycles=max_cycles, trace_calls=trace_calls
    )
    n, repeat, _, banks, _, accesses, fetches, _, _, _, cycles, (logs, *_) = result
    return Measurement(
        n, repeat, cycles, grouped(accesses), grouped(fetches), frozenset(q for q, _ in banks), logs
    )
