"""Copied bytes of a run as :class:`~deity_informant_evidence.trace.Facts` holds them
(docs/trace.md, *Copies*):
distinct ``(dst, src, under_io)`` pairs, given as runs ``[dst, src, length, under_io]``."""

from __future__ import annotations

import numpy as np

__all__ = ["aggregate", "pairs", "runs", "union"]


def _keys(dst, src, under):
    """Each pair's key ``dst << 17 | src << 1 | under_io``."""
    dst, src, under = (np.asarray(v, np.int64) for v in (dst, src, under))
    return dst << 17 | src << 1 | (under != 0)


def runs(keys):
    """``[[dst, src, length, under_io], ...]``, sorted: the pair ``keys``,
    ``dst << 17 | src << 1 | under_io`` each, merged into runs whose ``dst`` and ``src`` step by
    one together, ``under_io`` the same throughout."""
    k = np.unique(np.asarray(keys, np.int64))
    if not k.size:
        return []
    dst, src, under = k >> 17, k >> 1 & 0xFFFF, k & 1
    order = np.lexsort((dst, under, src - dst))
    dst, src, under = dst[order], src[order], under[order]
    new = np.r_[True, (np.diff(dst) != 1) | (np.diff(src) != 1) | (np.diff(under) != 0)]
    first = np.flatnonzero(new)
    length = np.diff(np.r_[first, len(dst)])
    rows = zip(dst[first].tolist(), src[first].tolist(), length.tolist(), under[first].tolist())
    return sorted([d, s, n, bool(u)] for d, s, n, u in rows)


def pairs(copies):
    """The pair keys of the runs ``copies`` (:func:`runs`' inverse)."""
    rows = np.array([[int(v) for v in r] for r in copies], np.int64).reshape(-1, 4)
    length = rows[:, 2]
    step = np.arange(int(length.sum())) - np.repeat(np.cumsum(length) - length, length)
    at = np.repeat(np.arange(len(rows)), length)
    return _keys(rows[at, 0] + step, rows[at, 1] + step, rows[at, 3])


def union(a, b):
    """The runs of every pair in either of the runs ``a`` and ``b``."""
    return runs(np.concatenate([pairs(a), pairs(b)]))


def aggregate(sites):
    """Runs across all store sites."""
    return runs(pairs([row for rows in sites.values() for row in rows]))
