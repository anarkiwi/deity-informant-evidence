"""Join witnessed paths while retaining the original certificate and store exclusions."""

import dataclasses

from . import banks as banked
from .proof import kept_scratch, merge
from .records import Synthesized


def _song_values(song, synthetic, name, unproved):
    """The value sets ``name`` of the song facts, with the synthetic facts' values for each
    byte the song facts neither bound nor read and no synthetic call stores unproven; for
    ``fetches``, a byte the song facts bind holds besides its own values those of the
    synthetic calls' fetches there that a certified call stores (``cells``)."""
    mine, theirs = getattr(song, name), getattr(synthetic, name)
    if mine is None:
        return None
    out = dict(mine)
    code = name == "fetches"
    cells = song.cells or {}
    for a, v in (theirs or {}).items():
        if a in mine:
            if code:
                out[a] = tuple(sorted(set(mine[a]) | (set(v) & set(cells.get(a, ())))))
        elif a not in unproved and not song.reads(a, code):
            out[a] = tuple(v)
    return dict(sorted(out.items()))


def stored(facts):
    """Every address a store of ``facts`` takes."""
    return frozenset().union(*(a for (_, store), a in facts.accesses.items() if store))


def _volatile_bytes(ranges):
    """The addresses of ``ranges`` (``(lo, hi)``)."""
    return frozenset(a for lo, hi in ranges for a in range(lo, min(hi, 0x10000)))


def unproven(song, synthesized):
    """``{pc: addresses}`` a synthetic call stores that no certified call of the song facts
    stores and that are not volatile: stores the certified runs never make, which the join
    leaves out (docs/synth.md#the-join); ``synthesized`` a :class:`Synthesized` or its
    ``facts``, which name no volatile memory."""
    syn = _synthetic(synthesized)
    if song.banks is not None:
        return banked.grouped((pc, a) for pc, _, a in banked.omitted(song, syn))
    volatile = synthesized.volatile if isinstance(synthesized, Synthesized) else ()
    held = stored(song) | _volatile_bytes(volatile)
    out = {}
    for (pc, store), addrs in syn.accesses.items():
        left = addrs - held
        if store and left:
            out[pc] = frozenset(left)
    return dict(sorted(out.items()))


def _synthetic(synthesized):
    """The synthetic facts of a :class:`Synthesized` or of the facts themselves."""
    return synthesized.facts if isinstance(synthesized, Synthesized) else synthesized


def _proven_stores(sets, unproven_at):
    """``sets`` (``{(pc, store, ...): frozenset}``) without the stores ``unproven_at``
    (``{pc: addresses}``) names; for ``bases``, ``(base, index)`` pairs whose address it
    names."""
    out = {}
    for key, got in sets.items():
        pc, store = key[0], key[1]
        if store and pc in unproven_at:
            bad = unproven_at[pc]
            got = frozenset(
                x for x in got if (sum(x) & 0xFFFF if isinstance(x, tuple) else x) not in bad
            )
        if got:
            out[key] = got
    return out


def frontier(song, syn):
    """The song facts with every one of the synthetic facts ``syn``, its stores among them,
    as synth's own frontier and proofs take them."""
    return _joined(song, syn, {}, _all_fetches(song, syn))


def _all_fetches(song, syn):
    """``fetches`` of the song facts with every synthetic value: a byte both bound holds
    both's values."""
    if song.fetches is None:
        return None
    out = dict(song.fetches)
    for a, v in (syn.fetches or {}).items():
        if a in out:
            out[a] = tuple(sorted(set(out[a]) | set(v)))
        elif not song.reads(a, True):
            out[a] = tuple(v)
    return dict(sorted(out.items()))


def join(song, synthesized):
    """The song facts with the synthetic ones (a :class:`Synthesized` or its ``facts``), for
    the paths a lifter takes (docs/synth.md#the-join): play stays proven by the song facts,
    whose records, per-state facts and cells are kept; code, edges, loads and the stores a
    certified call also makes are joined. A store only synthetic calls make
    (:func:`unproven`) is left out, so that it makes no byte variable."""
    syn = _synthetic(synthesized)
    if song.banks is not None:
        return banked.join(song, syn)
    bad = unproven(song, synthesized)
    every = frozenset().union(*bad.values())
    return _joined(song, syn, bad, _song_values(song, syn, "fetches", every))


def _joined(song, syn, bad, fetches):
    """The song facts with the synthetic facts ``syn`` but the stores ``bad`` names
    (:func:`unproven`), the joined ``fetches`` given."""
    every = frozenset().union(*bad.values())
    both = kept_scratch(song, syn), kept_scratch(syn, song)
    return dataclasses.replace(
        song,
        accesses=merge(song.accesses, _proven_stores(syn.accesses, bad)),
        executed=song.executed | syn.executed,
        edges=song.edges | syn.edges,
        slots=(
            None if song.slots is None else merge(song.slots, _proven_stores(syn.slots or {}, bad))
        ),
        bases=(
            None if song.bases is None else merge(song.bases, _proven_stores(syn.bases or {}, bad))
        ),
        cells=_song_values(song, syn, "cells", every),
        scratch=None if None in both else both[0] | both[1],
        fetches=fetches,
    )
