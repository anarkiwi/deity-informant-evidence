"""The entry points that certify an entry called again and again from each start state: of
every call by the planned pipeline (docs/planned.md), of a count of calls played, or over
port-selected memory (docs/facts.md)."""

import dataclasses
import functools

from tqdm import tqdm

from deity_informant_evidence import answers, banked
from deity_informant_evidence import facts as F
from deity_informant_evidence import observe, planned
from deity_informant_evidence.facts import LIMIT, Unproven
from deity_informant_evidence.statefacts import ASSUMED, each_state, given_values

__all__ = [
    "ASSUMED",
    "ASSUMED_ENTRY",
    "LIMIT",
    "Unproven",
    "certify",
    "certify_entry",
    "played",
]

#: What :func:`certify_entry`'s facts rest on, beside the check itself.
ASSUMED_ENTRY = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "every load of an input range is an input whose value steers only hardware writes",
    "the host calls the entry with A = 0 only",
)


# pylint: disable-next=too-many-arguments
def certify(
    states,
    pc,
    volatile,
    limit=LIMIT,
    *,
    calls=None,
    workers=1,
    machine=None,
    inputs=(),
    timings=None,
):
    """The :class:`~deity_informant_evidence.facts.Facts` of entry ``pc`` called with ``A = 0``
    from each of
    ``states`` (images of the whole address space): of every call (docs/planned.md), or with
    ``calls``, one count or one per state (None: every call), of that many (:func:`played`).
    A load of the half-open ``inputs`` may give any value and a branch on one go either way,
    where the calls load no other volatile byte (docs/facts.md#answers). ``timings`` is as
    :func:`deity_informant_evidence.planned.certify` takes it."""
    inputs = tuple(inputs)
    if machine is not None and inputs:
        raise ValueError("inputs are of a flat address space")
    if machine is not None:
        return banked.certify(states, pc, volatile, machine, limit, calls)
    if calls is None:
        return planned.certify(
            states, pc, volatile, limit, workers=workers, inputs=inputs, timings=timings
        )
    return played(
        states, pc, volatile, calls, limit, workers=workers, inputs=inputs, timings=timings
    )


# pylint: disable-next=too-many-arguments
def certify_entry(
    states,
    pc,
    volatile=(),
    values=False,
    *,
    limit=LIMIT,
    assumed=ASSUMED_ENTRY,
    calls=None,
    workers=1,
    inputs=(),
):
    """:func:`certify` for an entry of any program, ``states`` not said to be what an init
    leaves: the same facts resting on ``assumed``; of every call without ``values``, no field
    of values (:data:`~deity_informant_evidence.facts.VALUE_FIELDS`)."""
    got = certify(states, pc, volatile, limit, calls=calls, workers=workers, inputs=inputs)
    if calls is None and not values:
        got = dataclasses.replace(got, **{k: None for k in F.VALUE_FIELDS})
    return dataclasses.replace(got, assumed=tuple(assumed))


# pylint: disable-next=too-many-arguments
def played(states, pc, volatile, calls, limit=LIMIT, *, workers=1, inputs=(), timings=None):
    """The :class:`~deity_informant_evidence.facts.Facts` of ``calls`` calls of ``pc`` from each of
    ``states``, one count or one per state, what those calls do (docs/facts.md#length-mode);
    a state whose count is None certified for every call, and all of them joined; ``timings``
    is given the seconds of those."""
    states = [bytes(s) for s in states]
    counts = [calls] * len(states) if isinstance(calls, int) else list(calls)
    if len(counts) != len(states):
        raise ValueError(f"{len(counts)} call counts for {len(states)} states")
    got = {}
    keys = sorted(set(zip(states, counts)), key=lambda k: (k[0], -1 if k[1] is None else k[1]))
    volatile = tuple(volatile)

    def task(key):
        state, n = key
        if n is None:
            part, held, spent = planned.certified(state, pc, volatile, limit, inputs)
            joined = planned.join_states([state], pc, {state: part}, {state: held})
            return (joined, held.live), spent
        return _played(state, pc, volatile, n, limit, inputs), None

    results = each_state(task, keys, workers)
    for key, (result, spent) in tqdm(
        zip(keys, results), total=len(keys), desc="play", unit="state"
    ):
        got[key] = result
        if spent is not None and timings is not None:
            timings.append(spent)
    keys = list(zip(states, counts))
    facts = F.joined([got[k][0] for k in keys], states)
    joined = {"cells": facts.cells, "fetches": facts.fetches}
    certs = []
    for key in keys:
        part, live = got[key]
        given = {k: given_values(getattr(part, k), key[0], j) for k, j in joined.items()}
        own = {
            "edges": sorted([int(a), int(b)] for a, b in part.edges),
            **{k: {int(a): sorted(map(int, v)) for a, v in g.items()} for k, g in given.items()},
            "dead": sorted(map(int, part.scratch)),
            "live": sorted(map(int, live)),
        }
        rec = part.certificates[0]
        certs.append({**rec, "own": {**rec.get("own", {}), **own}})
    return dataclasses.replace(
        facts,
        certificates=tuple(certs),
        proven={pc: "certificate"},
        assumed=tuple(dict.fromkeys((*ASSUMED, *facts.assumed))),
    )


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _played(state, pc, volatile, calls, limit, inputs):
    plain = functools.partial(observe.played, state, pc, volatile, calls)
    part, held, *_ = answers.otherwise(plain, state, pc, volatile, inputs, limit, calls)
    return part, getattr(held, "live", held)
