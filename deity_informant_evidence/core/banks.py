"""Mapping-qualified path joins and exclusions."""

from collections import defaultdict
from dataclasses import replace

from . import proof as facts


def grouped(rows):
    """``{key: frozenset of values}`` of ``rows`` ``(*key, value)``, a key of one part bare."""
    out = defaultdict(set)
    for *key, value in rows:
        out[key[0] if len(key) == 1 else tuple(key)].add(value)
    return {k: frozenset(v) for k, v in out.items()}


def omitted(song, syn):
    """Synthetic stores without a certified store in that mapping or an output device."""
    held = {(b, a) for (_, w, b), at in song.bank_accesses.items() if w for a in at}
    held.update(syn.outputs)
    return {
        (q, b, a)
        for (q, w, b), at in syn.bank_accesses.items()
        if w
        for a in at
        if (b, a) not in held
    }


def join(song, syn):
    """Join bank-qualified witnesses, projecting only the retained accesses."""
    skip = omitted(song, syn)
    mapped = facts.merge(song.bank_accesses, syn.bank_accesses)
    accesses = [
        (q, w, b, a)
        for (q, w, b), at in mapped.items()
        for a in at
        if not w or (q, b, a) not in skip
    ]

    def retained(left, right):
        if left is None or right is None:
            return None
        return {
            k: vs
            for k, vs in facts.merge(left, right).items()
            if not k[1] or (k[0], k[2], k[4]) not in skip
        }

    fetched = facts.merge(song.bank_fetches, syn.bank_fetches)
    return replace(
        song,
        executed=song.executed | syn.executed,
        edges=song.edges | syn.edges,
        banks=facts.merge(song.banks, syn.banks),
        bank_fetches=fetched,
        bank_jumps=facts.merge(song.bank_jumps or {}, syn.bank_jumps or {}),
        bank_values=retained(song.bank_values, syn.bank_values),
        bank_bases=retained(song.bank_bases, syn.bank_bases),
        bank_accesses=grouped(accesses),
        fetches=grouped((a, v) for (a, _), vs in fetched.items() for v in vs),
        accesses=grouped((q, w, a) for q, w, _, a in accesses),
        outputs=song.outputs | syn.outputs,
    )
