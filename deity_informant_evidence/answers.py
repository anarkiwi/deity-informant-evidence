"""The proof of a start state whose calls load inputs: the facts of an entry's calls whatever
its inputs answer (docs/facts.md#answers)."""

import time

import numpy as np

# pylint: disable-next=no-name-in-module
from deity_informant_6502._execution import (
    answers,
)

from deity_informant_evidence import components as C
from deity_informant_evidence import compose as K
from deity_informant_evidence import facts as F
from deity_informant_evidence import observe
from deity_informant_evidence import statefacts as S
from deity_informant_evidence.layout import accesses_of, byte_sets, edges_of, flat, int_keys

#: What the facts rest on beside those of a state that loads no input.
ASSUMED_ANSWERS = (
    "a load of an input gives any byte, whatever the calls stored (docs/facts.md#answers)"
)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def otherwise(claim, state, pc, volatile, inputs, limit, calls=None):
    """What ``claim()`` gives, or where it is refused for its loads of volatile bytes and there
    are ``inputs``, the ``(Facts, Valued, seconds)`` of :func:`part`."""
    try:
        return claim()
    except F.Reads:
        if not inputs:
            raise
    t = time.perf_counter()
    facts, held = part(state, pc, volatile, inputs, limit, calls)
    return facts, held, {"answers": round(time.perf_counter() - t, 3)}


def _refused(pc, limit, why, at, what, addr):
    """The refusal ``(why, at, what, addr)`` of the native search, said of entry ``pc``."""
    if why == "decides":
        return observe.decides(pc, at, int(what), addr)
    return (
        f"entry ${pc:04X}"
        + {
            "volatile": f" loads a volatile address at ${at:04X}: ${addr:04X}, no input",
            "ends": f": a call ends {what} after ${at:04X} for some answers of its inputs",
            "states": f": its inputs' answers lead to more than {limit} states",
        }[why]
    )


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def part(state, pc, volatile, inputs, limit, calls=None):
    """``(Facts, Valued)`` of every call of ``pc`` from ``state``, or of the first ``calls``, each
    load of ``inputs`` any byte: what the calls from every state they may start from do;
    :class:`~deity_informant_evidence.facts.Unproven` where an answer decides an address or where a
    transfer
    other than a branch goes, or the states are more than ``limit``."""
    state = flat(state)
    given = [list(map(tuple, spans)) for spans in (inputs, volatile)]
    regs = C.registers(C.machine(state))
    got = answers(state, regs, pc, F.MAX_CYCLES, list(K.tables()), *given, limit, calls)
    if isinstance(got, tuple):
        raise F.Unproven(_refused(pc, limit, *got))
    acc = accesses_of(int_keys(got["accesses"]))
    edges = frozenset(edges_of(int_keys(got["edges"])))
    ran = frozenset({pc} | {q for e in edges for q in e})
    data, cand, stores, code = observe.byte_masks(state, F.Facts(acc, ran), given[0] + given[1])
    placed = observe.placed(got, acc, stores)
    image = np.frombuffer(state, np.uint8)
    values = {}
    for name, spots, loose in zip(("stored", "fetched"), (data, code & stores), got["loose"]):
        held = dict(zip(got[name][0], byte_sets(got[name][1])))
        spots, loose = set(np.flatnonzero(spots).tolist()), set(loose)
        bound = {a: tuple(sorted({int(image[a])} | held.get(a, set()))) for a in spots - loose}
        values[name] = bound, spots & loose
    spots, early = np.flatnonzero(cand).tolist(), set(got["early"])
    dead, live = [a for a in spots if a not in early], [a for a in spots if a in early]
    held = S.Valued(placed, values["stored"], values["fetched"], dead, live)
    record = _record(pc, got, calls)
    record |= {**held.record(), "open": {"not followed": sorted(held.cells_open)}}
    return (
        F.Facts(
            accesses=acc,
            executed=ran,
            edges=edges,
            proven={pc: "certificate"},
            certificates=(record,),
            states=(acc,),
            assumed=(*S.ASSUMED, ASSUMED_ANSWERS),
            slots=held.slots,
            bases=held.pairs,
            state_slots=(held.slots,),
            state_bases=(held.pairs,),
            cells=held.cells,
            scratch=held.dead,
            fetches=held.fetches,
            heights=None if calls is None else observe.stack_heights(got["heights"]),
        ),
        held,
    )


def _record(pc, got, calls):
    """The record of one start state whose states the search ``got`` ran."""
    counts = {k: got[k] for k in ("states", "forks", "passes")}
    return {
        "entry": pc,
        "form": "answers",
        "kind": "any answer",
        "closed": False,
        "calls": got["states"] if calls is None else int(calls),
        "scope": {"calls": calls},
        "ok": True,
        "assumed": [ASSUMED_ANSWERS],
        "feed": len(got["needed"]),
        "model": {
            "strategy": "every state by the needed bits, each branch on an input both ways",
            "needed": [[int(a), int(b)] for a, b in got["needed"]],
        },
        "cost": {
            "calls": got["states"],
            "situations": 0,
            "passes": [{"by": "answers", "calls": got["states"]}],
        },
        "exact": {"claim": "upper-bound", "by": "states", "checked": counts},
    }
