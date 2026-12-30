"""Routines whose needed bits a learner finds only by the constants a run loads, by the
registers it carries over a cut or by where its stack pointer goes: every edge and access of the
calls played is in the facts.
"""

import progs
import pytest

from deity_informant_evidence import runfacts as R

#: A high byte tested under a mask the low byte's top bit picks.
MASKED = (
    """
play: INC lo_
 BNE same
 INC hi_
same: LDA lo_
"""
    + " LSR A\n" * 7
    + """ TAX
 LDA hi_
 AND masks,X
 BEQ done
 CPX #1
 BNE done
 LDA #15
 STA $C018
done: RTS
masks: .byte $01,$80
lo_: .byte 0
hi_: .byte 0
"""
)

#: Y taken from a counter's high byte before the loop calls are cut at, and tested in it.
OVER_CUT = """
play: INC lo_
 BNE same
 INC hi_
same: LDY hi_
 LDX #2
loop: STX $C000
 CPY #100
 BNE next
 STY $C001
next: DEX
 BNE loop
 RTS
lo_: .byte 0
hi_: .byte 0
"""

#: X left by a call for the next one, whose loop tests it.
OVER_CALL = """
play: STX kept
 LDY #2
loop: STY $C000
 LDA kept
 CMP #100
 BNE next
 STA $C001
next: DEY
 BNE loop
 INC lo_
 BNE same
 INC hi_
same: LDX hi_
 RTS
kept: .byte 0
lo_: .byte 0
hi_: .byte 0
"""


#: A push through a stack pointer a counter's top byte moves, loaded back by its address.
MOVED = (
    """
play: INC lo_
 BNE same
 INC hi_
same: LDA #0
 STA $0180
 STA $0181
 TSX
 STX keep
 LDA hi_
"""
    + " LSR A\n" * 6
    + """ AND #1
 ORA #$80
 TAX
 TXS
 LDA #1
 PHA
 LDX keep
 TXS
 LDA $0181
 BEQ done
 STA $C018
done: RTS
lo_: .byte 0
hi_: .byte 0
keep: .byte 0
"""
)


@pytest.mark.parametrize(
    "src",
    [MASKED, OVER_CUT, OVER_CALL, MOVED],
    ids=["mask", "cut", "call", "stack"],
)
def test_facts_hold_what_later_calls_do(src):
    img, labels = progs.assemble(src)
    pc, spans = labels["play"], (progs.IO,)
    facts = R.certify([bytes(img)], pc, spans)
    played = R.certify([bytes(img)], pc, spans, calls=70000)
    assert facts.edges == played.edges and facts.accesses == played.accesses
    assert any(0xC001 in at or 0xC018 in at for at in played.accesses.values())
