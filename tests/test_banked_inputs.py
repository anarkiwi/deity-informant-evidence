"""The device inputs of memory mapped by a port (docs/facts.md#mapped-inputs): a load takes an
input where the port maps the devices in and the RAM below them where it does not, compared
with a port-switched jennings machine whose device answers are drawn."""

from collections import defaultdict

import numpy as np
import pytest
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from progs import IO, assemble

from deity_informant_evidence import banked, factsources, runfacts, synth
from deity_informant_evidence.layout import access_fields

CALLS = 12
EVERY = frozenset(range(256))
MAP = banked.Map(io={(v, IO[0]): IO[1] - IO[0] for v in (5, 6, 7)})
IN, OUT = "LDA #$05\nSTA $01\n", "LDA #$04\nSTA $01\n"
TAIL = """
cell: .byte $00
count: .byte $00
tab: .byte $01,$02,$03,$04
"""
#: Per program: its body, whether an answer reaches ``cell``, and the RAM below the devices.
FREE = {
    "device mapped in": (IN + "LDA $C020\nSTA $C001\nSTA {cell}", True),
    "ram mapped in": (OUT + "LDA $C020\nTAX\nINX\nSTX $C020\nBNE on\nINC {cell}\non: NOP", False),
    "the port at the load": (
        OUT + "INC $C020\nLDA $C020\nLDX #$05\nSTX $01\nLDX $C020\nSTX $C002\nSTA $C020\n"
        "AND #$01\nBEQ on\nINC {cell}\non: NOP",
        False,
    ),
    "one load, both": (
        "INC {count}\nLDX #$05\nJSR get\nSTA $C003\nLDX #$04\nJSR get\nCMP #$03\nBCC on\n"
        "STA {cell}\non: RTS\nget: STX $01\nLDA $C020\nLDY #$04\nSTY $01\nLDY {count}\nSTY $C020",
        False,
    ),
    "an input kept below the devices": (
        IN + "LDY $C020\n" + OUT + "STY $C030\nLDA $C030\nSTA {cell}",
        True,
    ),
    "overwritten below the devices": (
        IN + "LDY $C020\n" + OUT + "STY $C030\nLDA #$01\nSTA $C030\nLDX $C030\nLDA {tab},X\n"
        "STA {cell}",
        False,
    ),
    "a device store spares the ram": (
        IN + "LDA $C020\nSTA $C030\n" + OUT + "LDX $C030\nLDA {tab},X\nSTA {cell}",
        False,
    ),
    "changed in place": (IN + "INC $C020\n" + OUT + "DEC $C020\nLDA $C020\nSTA {cell}", False),
    "patched operand": (IN + "LDA $C020\nSTA {patch + 1}\npatch: LDA #$00\nSTA {cell}", True),
}
DECIDED = {
    "transfer": ("LDA $C020\nAND #$01\nBNE on\nINC {cell}\non: NOP", "C020"),
    "load": ("LDX $C020\nLDA {tab},X", "C020"),
    "store": ("LDX $C020\nSTA {tab},X", "C020"),
    "mapping": ("LDA $C020\nAND #$07\nSTA $01\nLDX #$05\nSTX $01", "C020"),
    "transfer, from the ram below, a call later": (
        OUT + "LDA $C030\nBNE on\nNOP\non: " + IN + "LDX $C020\n" + OUT + "STX $C030",
        "C020",
    ),
    "transfer, by a pointer": ("JMP ($C010)\nend: NOP", "C010"),
}


def _program(body, port=5):
    """The image of ``play`` of ``body``, entered with ``port``, and its labels."""
    img, at = assemble(f"play: {body}\nRTS\n{TAIL}")
    img[:2] = 7, port
    img[0xC010:0xC012] = at.get("end", 0).to_bytes(2, "little")
    return bytes(img), at


def _drawn(img, pc, seed):
    """``(accesses by mapping, edges, values)`` of the calls on the port-switched machine, each
    device read drawn: ``values`` ``(store, bank, address, value)`` of its data."""
    rng, mpu = np.random.default_rng(seed), MPU(memory=NativeMemory(img))
    mem, below, seen = mpu.memory, bytearray(img), []

    def bank():
        return (below[1] | ~below[0]) & 7

    def read(a):
        value = int(rng.integers(256)) if (bank(), IO[0]) in MAP.io and IO[0] <= a < IO[1] else None
        seen.append((False, bank(), a, below[a] if value is None else value))
        return value

    def write(a, value):
        seen.append((True, bank(), a, value))
        if (bank(), IO[0]) in MAP.io and IO[0] <= a < IO[1]:
            return below[a]
        below[a] = value
        return None

    mem.subscribe_to_read(range(0x10000), read)
    mem.subscribe_to_write(range(0x10000), write)
    accesses, edges, values = defaultdict(set), set(), set()
    for _ in range(CALLS):
        seen.clear()
        ran, log = mpu.run_to_rts_accesses(pc, 0, 10_000)
        steps = np.asarray(ran.pc, np.int64).tolist()
        edges |= set(zip(steps, steps[1:]))
        rows = iter(list(seen))
        for q, store, a in zip(*(x.tolist() for x in access_fields(np.asarray(log, np.int64)))):
            hit = next(r for r in rows if r[0] == bool(store) and r[2] == a)
            accesses[q, bool(store), hit[1]].add(a)
            values.add(hit)
    return dict(accesses), edges, values


@pytest.mark.parametrize("name", FREE)
def test_facts_hold_for_every_answer(name):
    """The mapped facts are the port-switched machine's whatever the devices answer."""
    body, reached = FREE[name]
    img, at = _program(body)
    facts = runfacts.certify([img], at["play"], (), calls=CALLS, machine=MAP)
    held = defaultdict(set)
    for (_, store, bank, _, a), values in facts.bank_values.items():
        held[store, bank, a] |= values
    drawn = defaultdict(set)
    for seed in range(8):
        accesses, edges, values = _drawn(img, at["play"], seed)
        assert accesses == facts.bank_accesses and edges == facts.edges
        for *key, value in values:
            drawn[tuple(key)].add(value)
    assert held.keys() == drawn.keys()
    for key, values in held.items():
        assert values == (EVERY if values == EVERY else drawn[key]) >= drawn[key]
    for key, values in held.items():
        store, bank, a = key
        if not store and IO[0] <= a < IO[1] and (bank, IO[0]) in MAP.io:
            assert values == EVERY
    ways = [v for (store, _, a), v in held.items() if store and a == at["cell"]]
    assert any(v == EVERY for v in ways) is reached


def test_an_input_reaches_what_it_is_stored_to():
    """The values of a device store and of patched code an answer reaches are not bounded."""
    img, at = _program(FREE["patched operand"][0])
    facts = runfacts.certify([img], at["play"], (), calls=CALLS, machine=MAP)
    assert facts.bank_fetches[at["patch"] + 1, 5] == EVERY
    assert facts.fetches[at["patch"] + 1] == tuple(range(256))
    assert facts.bank_fetches[at["patch"], 5] == {0xA9}
    img, at = _program(FREE["the port at the load"][0])
    facts = runfacts.certify([img], at["play"], (), calls=CALLS, machine=MAP)
    by = {k[1:3] + k[4:]: v for k, v in facts.bank_values.items()}
    assert by[True, 5, 0xC002] == EVERY
    assert by[True, 5, 0xC020] == set(range(1, CALLS + 1))


@pytest.mark.parametrize("name", DECIDED)
def test_an_answer_deciding_what_runs_is_refused(name):
    body, addr = DECIDED[name]
    img, at = _program(body)
    with pytest.raises(runfacts.Unproven, match=rf"{addr} decides the {name.split(',')[0]} at"):
        runfacts.certify([img], at["play"], (), calls=CALLS, machine=MAP)


def test_code_in_a_rom_is_no_byte_below_it():
    """An answer stored below a ROM labels the RAM there, not the code run from the ROM."""
    body = IN + "LDA $C020\nSTA $A000\nJSR $A000\n" + OUT + "LDX $A000\nSTX $C001"
    img, at = _program(body)
    machine = banked.Map({(5, 0xA000): b"\xea\x60"}, MAP.io)
    facts = runfacts.certify([img], at["play"], (), calls=CALLS, machine=machine)
    assert facts.bank_fetches[0xA000, 5] == {0xEA}
    assert {v for k, v in facts.bank_values.items() if k[1:3] == (False, 4)} == {EVERY}


def test_code_in_a_device_and_every_call_are_refused():
    """No answer is an instruction, and forever mode takes no input."""
    img, at = _program("JMP $C000")
    with pytest.raises(runfacts.Unproven, match="volatile read at .C000"):
        runfacts.certify([img], at["play"], (), calls=CALLS, machine=MAP)
    img, at = _program(FREE["device mapped in"][0])
    with pytest.raises(runfacts.Unproven, match="volatile read at .C020"):
        runfacts.certify([img], at["play"], (), machine=MAP)


def test_a_call_that_waits_for_a_device_names_it():
    """A call an answer keeps from returning is refused by the device it read."""
    img, at = _program("NOP\nloop: LDA $C020\nCMP #$FF\nBNE loop")
    with pytest.raises(runfacts.Unproven, match="Cycles.*C020"):
        runfacts.certify([img], at["play"], (), calls=1, machine=MAP)


def test_volatile_ram_is_an_input_too():
    """A volatile span of RAM answers any byte at each load, whatever was stored to it."""
    img, at = _program("LDA #$01\nSTA $3000\nLDA $3000\nSTA {cell}")
    facts = runfacts.certify([img], at["play"], [(0x3000, 0x3001)], calls=CALLS, machine=MAP)
    by = {k[1::3]: v for k, v in facts.bank_values.items()}
    assert (by[True, 0x3000], by[False, 0x3000], by[True, at["cell"]]) == ({1}, EVERY, EVERY)


SIDE = IN + "LDX $C020\nSTX $C001\n" + OUT + "LDA {tab}\nBNE on{use}\non: STX {count}"
MAPPED_IN = "\nLDY #$05\nSTY $01\n"


def _synthesized(body):
    """``(facts, synth result, labels)`` of ``body`` with a byte a run may change at ``tab``."""
    img, at = _program(body)
    facts = runfacts.certify([img], at["play"], (), calls=CALLS, machine=MAP)
    return facts, synth.synth([img], at["play"], (), facts, machine=MAP, quiet=True), at


def test_a_synthetic_run_reads_the_devices_the_songs_read():
    """A side is taken past a load the certified calls make, its facts any answer's, and loads
    the RAM below a device they never read."""
    _, got, at = _synthesized(SIDE.replace("{use}", "\nLDY $C021"))
    [run] = got.runs
    assert [a for a, _, _ in run.changed] == [at["tab"]]
    values = {k[1:3] + k[4:]: v for k, v in run.facts.bank_values.items()}
    assert values[False, 5, 0xC020] == values[True, 4, at["count"]] == EVERY
    assert values[False, 4, 0xC021] == {0}
    row = factsources.Sources(got).record("bank_access", (at["play"] + 4, False, 5, 0xC020))
    assert row["joined"] and {o["origin"] for o in row["origins"]} == {"song", "synthetic"}


@pytest.mark.parametrize(
    "use, why",
    [
        (MAPPED_IN + "CPX $C020\nBMI on", "$C020 decides the transfer"),
        (MAPPED_IN + "LDY $C022", "volatile read at $C022"),
    ],
)
def test_a_side_an_answer_decides_or_no_song_reads_is_open(use, why):
    """No synthetic run is accepted on one answer, or on a device the songs never read."""
    _, got, _ = _synthesized(SIDE.replace("{use}", use))
    assert not got.runs and why in got.sides[0].why


def test_the_ram_below_a_device_is_no_input_of_its_load():
    """A branch on that RAM is taken by changing it; a load of the device is not its reader."""
    body = OUT + "LDA $C030\nBNE on\nINC {cell}\non: " + IN + "LDA $C030\nSTA $C001"
    _, got, _ = _synthesized(body)
    assert [a for r in got.runs for a, _, _ in r.changed] == [0xC030]
    _, got, _ = _synthesized(IN + "LDA $C020\nSTA $C001\nLDA {tab}\nBEQ on\nNOP\non: NOP")
    assert not np.frombuffer(got.evidence.song, bool)[IO[0] : IO[1]].any()
