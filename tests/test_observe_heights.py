"""The stack heights length mode's facts give each instruction (docs/facts.md#length-mode)."""

import helpers as H
import pytest

from deity_informant_evidence import facts as F
from deity_informant_evidence import runfacts, trace

#: Play pushes its counter's bytes in a loop, pulls them, and calls a routine.
PUSHES = """
play:
    ldx cnt
push:
    pha
    dex
    bne push
    ldx cnt
pull:
    pla
    dex
    bne pull
    jsr sub
    inc cnt
    rts
sub:
    rts
cnt !byte 1
"""


def test_a_loops_pushes_give_each_height_its_calls_reach():
    """The first call pushes one byte, the second two: the facts of one call hold its heights
    alone, those of two calls both, and states join."""
    mem, labels = H.image(PUSHES)
    play, push, pull, sub = (labels[n] for n in ("play", "push", "pull", "sub"))
    one, two = (runfacts.certify_entry([mem], play, [], calls=n) for n in (1, 2))
    assert (one.heights[push], one.heights[pull]) == ({0}, {-1})
    assert (two.heights[push], two.heights[pull]) == ({0, -1}, {-1, -2})
    assert two.heights.keys() == two.executed and two.heights[sub] == {-2}
    more = bytearray(mem)
    more[labels["cnt"]] = 2
    assert runfacts.certify_entry([mem, bytes(more)], play, [], calls=1).heights == two.heights


#: Play moves its stack pointer by a counter, so the same instructions run at other heights.
MOVES = """
play:
    tsx
    stx keep
    lda cnt
    and #7
    ora #$80
    tax
    txs
    pha
    ldx keep
    txs
    inc cnt
    rts
cnt !byte 0
keep !byte 0
"""


@pytest.mark.parametrize("src", [PUSHES, MOVES], ids=["pushes", "moves"])
def test_heights_are_those_of_every_call_traced(src):
    """The heights noted once per class of run are those a trace of every call gives."""
    mem, labels = H.image(src)
    traced = trace.Session(bytes(mem), F.MAX_CYCLES, True, None)
    for _ in range(40):
        traced.call(labels["play"])
    want = {q: set(h) for q, h in trace.heights_of(traced.fold()[0]).items()}
    assert runfacts.certify_entry([mem], labels["play"], [], calls=40).heights == want


def test_facts_of_every_call_give_no_heights():
    """Without ``calls`` the facts claim no heights."""
    mem, labels = H.image(PUSHES.replace("inc cnt", "nop"))
    assert runfacts.certify_entry([mem], labels["play"], []).heights is None
