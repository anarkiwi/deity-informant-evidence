"""The parts of deity_informant_evidence.components that need no native core."""

import pytest

from deity_informant_evidence import components as C
from deity_informant_evidence.native import CONST, REG


def test_locations_are_named_as_addresses_registers_and_constants():
    assert C.location(0x00FB) == "$00FB" and C.location(CONST + 0x1003) == "#$1003"
    assert C.location(REG + 99) == "r99" and C.location(REG + 1) == C.REGISTERS[1]


def test_calls_are_driven_in_chunks_and_a_call_not_ending_at_its_rts_raises():
    asked, done = [], []
    C.drive(lambda n: asked.append(n) or "sp", 2 * C.CHUNK + 5, "t", done.append)
    assert asked == done == [C.CHUNK, C.CHUNK, 5]
    C.drive(lambda n: asked.append(n) or "sp", 3, "t")
    assert asked[-1] == 3
    stops = iter(["sp", "brk"])
    with pytest.raises(RuntimeError, match="after 4096"):
        C.drive(lambda n: next(stops), 3 * C.CHUNK, "t", done.append)


def ram_at(code, at=0x1000):
    """A RAM with ``code`` at ``at``."""
    ram = bytearray(0x10000)
    ram[at : at + len(code)] = code
    return ram
