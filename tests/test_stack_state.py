"""State kept on the stack page: a call reading what an earlier one left there is refused, and
what a call pushes for itself certifies."""

import progs
import pytest

from deity_informant_evidence import runfacts as R

#: A counter in the stack page by its address, by a pull past the frame and by an
#: index; each read as the call before left it.
CARRIED = {
    "absolute": "play: INC $0120\n LDA $0120\n BNE done\n STA $C018\ndone: RTS",
    "pulled": """
play: LDA $01F0
 TSX
 STX keep
 LDX #$EF
 TXS
 PLA
 CLC
 ADC #1
 PHA
 LDX keep
 TXS
 RTS
keep: .byte 0
""",
    "indexed": "play: LDX #5\n DEC $0110,X\n BNE done\n STA $C018\ndone: RTS",
}

#: What a call pushes before a loop calls are cut at, pulled past it.
OVER_CUT = """
play: INC lo_
 BNE same
 INC hi_
same: LDA hi_
 PHA
 LDX #2
loop: STX $C000
 JSR sub
 DEX
 BNE loop
 PLA
 CMP #100
 BNE done
 STA $C018
done: RTS
sub: PHP
 PLP
 RTS
lo_: .byte 0
hi_: .byte 0
"""

#: A stack-page table no call stores to, and a byte each call stores before it loads it.
OWN = """
play: LDX lo_
 LDA $0110,X
 STA $C018
 STX $0130
 LDA $0130
 AND #3
 TAX
 INX
 STX lo_
 RTS
lo_: .byte 0
"""


@pytest.mark.parametrize("src", CARRIED.values(), ids=CARRIED)
def test_a_stack_byte_read_as_an_earlier_call_left_it_is_refused(src):
    img, at = progs.assemble(src)
    with pytest.raises(R.Unproven, match=r"reads \$01[0-9A-F]{2}, on the stack page, as an ear"):
        R.certify([bytes(img)], at["play"], (progs.IO,))


@pytest.mark.parametrize("src", [OVER_CUT, OWN], ids=["over the cut", "a call's own"])
def test_a_call_s_own_stack_is_no_state(src):
    img, at = progs.assemble(src)
    facts = R.certify([bytes(img)], at["play"], (progs.IO,))
    played = R.certify([bytes(img)], at["play"], (progs.IO,), calls=70000)
    assert facts.edges == played.edges and facts.accesses == played.accesses
