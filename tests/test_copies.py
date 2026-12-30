"""deity_informant_evidence.copies' runs of copied bytes, and the fields of ``trace.Facts`` that a
free-running
machine gives: their JSON form, their union and their selection by mapping."""

import numpy as np

from deity_informant_evidence import copies
from deity_informant_evidence.core.observation import Facts


def test_union_merges_per_destination():
    a = Facts(copies=[[0x0400, 0x1000, 4, False]], copies_dropped=1)
    b = Facts(copies=[[0x0404, 0x1004, 2, False], [0x0402, 0x2000, 1, False]], copies_dropped=2)
    u = a.union(b)
    assert u.copies == [[0x0400, 0x1000, 6, False], [0x0402, 0x2000, 1, False]]
    assert u.copies_dropped == 3
    assert a.union(Facts()).copies == a.copies
    assert not Facts().union(Facts()).copies


def test_runs_split_where_under_io_or_the_step_changes():
    dst = np.array([0xCFFE, 0xCFFF, 0xD000, 0x10, 0x11, 0x12])
    src = np.array([0x2000, 0x2001, 0x2002, 0x30, 0x31, 0x40])
    under = (dst >= 0xD000) & (dst <= 0xDFFF)
    keys = copies._keys(dst, src, under)  # pylint: disable=protected-access
    got = copies.runs(np.concatenate([keys, keys[:2]]))
    assert got == [
        [0x10, 0x30, 2, False],
        [0x12, 0x40, 1, False],
        [0xCFFE, 0x2000, 2, False],
        [0xD000, 0x2002, 1, True],
    ]
    assert sorted(copies.pairs(got).tolist()) == sorted(keys.tolist())
    assert copies.runs([]) == [] and copies.pairs([]).size == 0


def test_union_keeps_distinct_sites_and_projects_copies():
    first = [[0x400, 0x1000, 2, False]]
    second = [[0x402, 0x1002, 2, False]]
    left = Facts(copies=first, copy_pcs={(0x8000, 7): first}, cart_copies={(0x8000, 1): first})
    right = Facts(
        copies=second,
        copy_pcs={(0x8000, 7): second, (0x8000, 4): second},
        cart_copies={(0x8000, 1): second, (0x8000, 0): second},
    )
    merged = left.union(right)
    assert merged.copy_pcs[0x8000, 7] == [[0x400, 0x1000, 4, False]]
    assert merged.cart_copies == {(0x8000, 1): [[0x400, 0x1000, 4, False]], (0x8000, 0): second}
    assert merged.for_bank(4).copies == second
    assert not merged.for_bank(6).copies
    assert merged == Facts.loads(merged.dumps())


def test_absent_copies_read_back_empty():
    kept = Facts(copies=[[0x0400, 0x1000, 4, False]], copies_dropped=3)
    assert Facts.loads(kept.dumps()) == kept
    assert "copies" not in Facts().to_dict() and "copies_dropped" not in Facts().to_dict()
    old = kept.to_dict()
    del old["copies"], old["copies_dropped"]
    assert Facts.from_dict(old) == Facts()


def _seen(mapping, addr, beam):
    """The facts of a store to ``addr`` at $1000 and its successor, run under ``mapping``."""
    return Facts(
        starts=[0x1000, 0x1003],
        edges=[(0x1000, 0x1003)],
        banks={0x1000: [mapping], 0x1003: [mapping]},
        fetches={0x1000: [0x8D], 0x1003: [0x60]},
        accesses={(0x1000, True): [addr]},
        entries={0x1000: "irq"},
        entry_beams={0x1000: [beam]},
        io_beams={(0x1000, addr, "write"): [beam]},
        cart_reads={(0x1000, mapping): [0x8000]},
        bank_edges=[(0x1000, mapping, 0x1003, mapping)],
        bank_fetches={(0x1000, mapping): [0x8D], (0x1003, mapping): [0x60]},
        bank_accesses={(0x1000, True, mapping): [addr]},
        bank_entry_beams={(0x1000, mapping): [beam]},
        bank_io_beams={(0x1000, addr, "write", mapping): [beam]},
        drives={8: Facts(starts=[addr])},
    )


def test_free_run_facts_round_trip_join_and_split_by_mapping():
    a, b = _seen(5, 0xD020, [10, 3]), _seen(7, 0xD021, [9, 1])
    both = a.union(b)
    assert Facts.loads(both.dumps()) == both
    assert both.entry_beams == {0x1000: [[9, 1], [10, 3]]}
    assert both.accesses == {(0x1000, True): [0xD020, 0xD021]}
    assert both.drives[8].starts == [0xD020, 0xD021]
    for mapping, one in ((5, a), (7, b)):
        view = both.for_bank(mapping)
        assert (view.starts, view.edges, view.banks) == (one.starts, one.edges, one.banks)
        assert (view.fetches, view.accesses) == (one.fetches, one.accesses)
        assert (view.io_beams, view.entry_beams) == (one.io_beams, one.entry_beams)
    assert not both.for_bank(6).starts
