"""deity_informant_evidence.components: calls, accesses and drives."""

import numpy as np
import pytest
from deity_informant_analysis.flow.semantics import REGISTERS
from helpers import image

from deity_informant_evidence import components as C
from deity_informant_evidence.native import REG, Remap, periods_of

PLAY = 0x1000
NAME = {n: REG + i for i, n in REGISTERS.items()}


def seen(ram, calls):
    """Distinct data accesses and edges of ``calls`` calls."""
    _end, _states, acc, edges = C.machine(ram).orbit(PLAY, 0, C.MAX_CYCLES, calls)
    return set(acc.tolist()), set(edges.tolist())


LATE = """
    inc m
    lda m
    cmp #200
    bcc +
    ldx k
    lda tab,x
    sta $b400
    inx
    cpx #3
    bne ++
    ldx #0
++  stx k
+   rts
m   !byte 0
k   !byte 0
tab !byte 1, 2, 3
"""


TABLE = """
    ldx idx
    lda tab,x
    sta $b400
    lda vib
    sta $b401
    inc vib
    inx
    txa
    and #3
    sta idx
    rts
idx !byte 0
vib !byte 0
tab !byte 1, 2, 3, 4
"""


COMBO = """
    inc c
    inc y
    lda #0
    bit c
    bpl +
    lda y
+   bit c
    bvc +
    sta z
+   rts
c !byte 0
y !byte 7
z !byte 0
"""


SONG = """
    ldx i
    lda tab,x
    sta $b400
    inx
    cpx #8
    bne +
    ldx #0
+   stx i
    rts
i   !byte 0
tab !byte 1, 2, 3, 4, 5, 6, 7, 8
"""


INDEXED = """
    ldx pos
ld  lda table,x
st  sta $b400
    inx
    txa
    and #3
    sta pos
    rts
pos   !byte 0
table !byte 1, 2, 3, 4
"""


VOICES = """
    ldx #14
loop lda pos,x
st  sta $b400,x
    inc pos,x
    lda flag,x
br  beq +
    lda #1
    sta $b404,x
+   lda flag,x
    eor #1
    sta flag,x
    dex
    dex
    dex
    dex
    dex
    dex
    dex
    bpl loop
    rts
pos  !fill 15, 0
flag !fill 15, 0
"""


# A Python reference of the native taint run, from dataflow.flow per executed instruction.


def _loc(x):
    return NAME[x] if isinstance(x, str) else x


def test_a_projection_s_first_repeat_and_the_break_of_its_period():
    rng = np.random.default_rng(1)
    for mu, lam, n in ((0, 1, 10), (3, 7, 50), (5000, 30000, 80000), (2, 9000, 9001)):
        states = rng.permutation(1 << 20)[: mu + lam].astype(np.uint32)
        seq = np.concatenate([states[:mu], np.resize(states[mu:], n - mu)])
        rows = np.ascontiguousarray(seq.view(np.uint8).reshape(-1, 4))
        want = None if n < mu + lam + 1 else (mu, lam)
        assert periods_of(rows, [[0, 1, 2, 3]]) == [(want, None)]
    rows = np.zeros((12, 3), np.uint8)
    rows[:, 0] = np.arange(12) % 3
    rows[:, 1] = [9, 1, 2, 9, 1, 2, 9, 1, 5, 9, 1, 2]
    rows[:, 2] = np.arange(12)
    subsets = [[0, 1], [0], [2], [1, 0]]
    got = periods_of(rows, subsets)
    assert periods_of(np.asfortranarray(rows), subsets, workers=3) == got
    with pytest.raises(ValueError, match="workers"):
        periods_of(rows, subsets, workers=0)
    assert got[0] == ((0, 3), 4), "rows 4, 7 agree; 5, 8 do not"
    assert got[1:] == [((0, 3), None), (None, None), got[0]]
    with pytest.raises(ValueError):
        periods_of(rows, [[3]])
    with pytest.raises(ValueError):
        periods_of(rows[:, ::2], [[0]])


def _data(calls, n):
    """The orbit-style keys ``pc << 17 | write << 16 | address`` of the loads and stores a
    :class:`~deity_informant_evidence.components.Calls` first sees in its first ``n`` calls."""
    keys = calls.seen("accesses", n)[0].astype(np.int64)
    kind = (keys >> 16) & 7
    load, store = C.ACCESSES.index("load"), C.ACCESSES.index("store")
    keys = keys[(kind == load) | (kind == store)]
    return set(((keys >> 19) << 17 | ((keys >> 16) & 7 == store) << 16 | keys & 0xFFFF).tolist())


@pytest.mark.parametrize("src", ["LATE", "COMBO", "TABLE"])
def test_calls_see_the_accesses_and_edges_an_orbit_does(src):
    ram, _ = image(globals()[src])
    calls = C.Calls(ram, PLAY).run(300)
    for n in (1, 120, 300):
        acc, edges = seen(ram, n)
        assert _data(calls, n) == acc
        assert set(calls.seen("edges", n)[0].tolist()) == edges


def test_calls_name_a_redirected_access_by_its_address():
    src = """
ld  lda $0400
    sta $0401
    rts
"""
    ram, s = image(src)
    table = np.full(0x10000, -1, np.int32)
    table[0x0400], table[0x0401] = 0x0403, -2
    remap = Remap({s["ld"]: table, s["ld"] + 3: table})
    calls = C.Calls(ram, PLAY, remap=remap).run(2)
    m = C.machine(ram)
    _end, _states, acc, _edges = m.orbit(PLAY, 0, C.MAX_CYCLES, 2, remap=remap)
    assert (
        _data(calls, 2)
        == set(acc.tolist())
        == {
            s["ld"] << 17 | 0x0400,
            (s["ld"] + 3) << 17 | 1 << 16 | 0x0401,
        }
    )


def test_drive_runs_in_chunks_reports_progress_and_raises_on_a_call_that_fails(monkeypatch):
    monkeypatch.setattr(C, "CHUNK", 3)
    ran, done = [], []
    C.drive(lambda n: ran.append(n) or "sp", 8, "", done.append)
    assert ran == done == [3, 3, 2]
    C.drive(lambda n: "sp", 8, "bar")
    with pytest.raises(RuntimeError, match="a call after 3 ended at 'jam', not its RTS"):
        C.drive(lambda n: "jam" if ran.append(n) or len(ran) > 4 else "sp", 8, "")
