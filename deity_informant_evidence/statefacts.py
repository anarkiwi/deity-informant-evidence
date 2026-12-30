"""What the certified calls of one start state give beside their accesses and edges, what its
record keeps of it for the join over the states, and what it all rests on: shared by every
proof of a state (docs/facts.md#records)."""

from concurrent.futures import ThreadPoolExecutor

from deity_informant_evidence import cost

#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "an entry but init loads no volatile address, but for calls played (docs/facts.md#inputs)",
    "the host calls each entry but init with A = 0 only",
    "each start state is the one init leaves on the machine for its A",
)


def each_state(task, keys, workers):
    """Yield ``task(key)`` of ``keys`` in their order, by up to ``workers`` threads; on this one
    where its work is counted (:func:`deity_informant_evidence.cost.recording`)."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1 or len(keys) < 2 or cost.counting():
        yield from map(task, keys)
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(keys))) as pool:
            yield from pool.map(task, keys)


def given_values(bound, state, joined):
    """``{addr: values}`` a start state gives the joined ``{addr: values}``: those it
    binds (``bound``), and of a byte it does not, the value it holds there."""
    return {a: tuple(bound.get(a, (state[a],))) for a in joined}


def own_record(edges, values, given):
    """What a state's record keeps of the facts the join over the states takes from it: its
    ``edges`` ``[[pc, next], ...]``; ``cells`` and ``fetches`` ``{addr: [values]}`` it gives
    the joined ones (:func:`given_values`), and those it leaves open; ``dead`` and ``live``
    (:class:`Valued`); each ascending."""
    return {
        "edges": sorted([int(a), int(b)] for a, b in edges),
        **{k: {int(a): sorted(map(int, v)) for a, v in got.items()} for k, got in given.items()},
        "cells_open": sorted(map(int, values.cells_open)),
        "fetches_open": sorted(map(int, values.fetches_open)),
        "dead": sorted(map(int, values.dead)),
        "live": sorted(map(int, values.live)),
    }


class Valued:
    """What the certified calls of one state give beside their accesses and edges.

    Attributes:
        slots, pairs: ``{(pc, store, i): frozenset}`` of addresses and of ``(base, index)``,
            as a lifter's run facts hold them (``slots``, ``bases``).
        open: the instructions whose accesses no fixed count places.
        cells, fetches: ``{addr: tuple of values}`` of the bound data cells and code cells.
        cells_open, fetches_open: the cells of each kind the calls do not bound, a data cell
            that may hold every value among them.
        dead, live: the bytes no call loads before storing it, and those some call does.
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(self, placed, cells, fetches, dead, live, every=True):
        self.slots, self.pairs, self.open = placed
        every = {a for a, v in cells[0].items() if len(v) == 0x100} if every else set()
        self.cells = {a: v for a, v in cells[0].items() if a not in every}
        self.cells_open = set(cells[1]) | every
        self.fetches, self.fetches_open = fetches
        self.dead, self.live = frozenset(dead), frozenset(live)

    def record(self):
        """The JSON-ready counts of a certificate's record."""
        return {
            "slots": len(self.slots),
            "slots_open": [f"{q:04x}" for q in sorted(self.open)],
            "cells": len(self.cells),
            "cells_open": len(self.cells_open),
            "fetches": len(self.fetches),
            "fetches_open": [f"{a:04x}" for a in sorted(self.fetches_open)],
            "scratch": len(self.dead - self.live),
        }
