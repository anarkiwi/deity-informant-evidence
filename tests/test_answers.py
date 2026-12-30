"""Every call of an entry whatever its inputs answer (docs/facts.md#answers)."""

import collections

import numpy as np
import pytest
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from progs import IO, assemble

from deity_informant_evidence import runfacts, synth
from deity_informant_evidence.layout import access_fields

INPUTS = ((0xC020, 0xC022),)
CALLS = 600
CELLS = ("a", "b", "c", "d", "lo", "hi", "done")
TAIL = "\nRTS\ntab: .byte 1,2,3,4\n" + "".join(f"{x}: .byte 0\n" for x in CELLS)
#: Per program: its body, and labels of instructions only some answers reach.
FOLLOWED = {
    "both sides": ("LDA $C020\nBMI on\nx: INC {a}\non: NOP", ["x"]),
    "a call later": ("LDA {a}\nBEQ on\nx: STA $C001\non: LDA $C020\nSTA {a}", ["x"]),
    "a chain longer than the period": (
        "LDA {c}\nBEQ on\nx: STA $C001\non: LDA {b}\nSTA {c}\nLDA {a}\nSTA {b}\n"
        "LDA $C020\nSTA {a}",
        ["x"],
    ),
    "a gate a counter opens late": (
        "INC {lo}\nBNE same\nINC {hi}\nsame: LDA $C020\nAND {hi}\nBEQ on\nx: STA $C001\non: NOP",
        ["x"],
    ),
    "a byte one side alone reads": (
        "INC {lo}\nBNE same\nINC {hi}\nsame: LDA $C020\nBMI on\nLDA {hi}\nCMP #2\nBNE on\n"
        "x: STA $C001\non: NOP",
        ["x"],
    ),
    "a choice made once, tested late": (
        "LDA {done}\nBNE run\nINC {done}\nLDA $C020\nBMI other\nINC {a}\nother: INC {a}\n"
        "run: INC {lo}\nLDA {lo}\nCMP #9\nBNE on\nLDA {a}\nCMP #2\nBNE y\nx: STA $C001\n"
        "JMP on\ny: STA $C002\non: NOP",
        ["x", "y"],
    ),
    "a wait": ("NOP\nwait: LDA $C021\nBPL wait\nx: STA $C001", ["x"]),
    "a wait for the RAM below": ("NOP\nwait: LDA $C021\nBEQ wait\nx: STA $C001", ["x"]),
}
REFUSED = {
    "load": "LDA $C020\nAND #3\nTAX\nLDA {tab},X\nSTA $C001",
    "store, a call later": "LDX {a}\nSTA {tab},X\nLDA $C020\nAND #3\nSTA {a}",
    "transfer": "LDA #$10\nPHA\nLDA $C020\nPHA\nRTS",
}


def _certified(body, limit=1 << 18, **kw):
    img, at = assemble(f"play: {body}{TAIL}")
    kw.setdefault("inputs", INPUTS)
    return img, at, runfacts.certify([bytes(img)], at["play"], (IO,), limit, **kw)


def _drawn(img, pc, seed):
    """``(accesses, edges, {cell: values})`` of calls with each input drawn, 0 or $FF often."""
    rng, mpu = np.random.default_rng(seed), MPU(memory=NativeMemory(bytearray(img)))

    def pick(_):
        return int(rng.choice([0, 0xFF, rng.integers(256)]))

    mpu.memory.subscribe_to_read(range(*INPUTS[0]), pick)
    held = collections.defaultdict(set)
    mpu.memory.subscribe_to_write(range(0x1000, 0x1100), lambda a, v: held[a].add(v))
    accesses, edges = set(), set()
    for _ in range(CALLS):
        ran, log = mpu.run_to_rts_accesses(pc, 0, 100_000)
        q = np.asarray(ran.pc, np.int64).tolist()
        edges.update(zip(q[:-1], q[1:]))
        at, store, ea = access_fields(np.asarray(log, np.int64))
        accesses.update(zip(at.tolist(), store.astype(bool).tolist(), ea.tolist()))
    return accesses, edges, held


@pytest.mark.parametrize("name", FOLLOWED)
def test_every_call_is_within_the_facts(name):
    body, late = FOLLOWED[name]
    img, at, facts = _certified(body)
    held = {(q, w, a) for (q, w), ea in facts.accesses.items() for a in ea}
    for seed in range(4):
        accesses, edges, stored = _drawn(img, at["play"], seed)
        assert accesses <= held and edges <= facts.edges
        assert all(v <= set(facts.cells[a]) for a, v in stored.items() if a in facts.cells)
    assert {at[x] for x in late} <= facts.executed
    record = facts.certificates[0]
    assert (record["kind"], record["scope"]) == ("any answer", {"calls": None})
    assert record["exact"]["claim"] == "upper-bound"


@pytest.mark.parametrize("name", REFUSED)
def test_an_address_or_a_transfer_past_a_branch_is_refused(name):
    what = name.split(",", maxsplit=1)[0]
    with pytest.raises(runfacts.Unproven, match=rf"C020 decides the {what} at"):
        _certified(REFUSED[name])


def test_other_volatile_loads_are_refused():
    with pytest.raises(runfacts.Unproven, match=r"\$C030, no input"):
        _certified("LDA $C020\nLDA $C030")


def test_a_call_no_answer_ends_is_refused():
    with pytest.raises(runfacts.Unproven, match="ends Cycles"):
        _certified("LDA $C020\nBMI on\nstop: JMP stop\non: NOP")


def test_states_past_the_limit_are_refused():
    body = FOLLOWED["a byte one side alone reads"][0]
    with pytest.raises(runfacts.Unproven, match="more than 1000 states"):
        _certified(body, 1000)


def test_a_count_of_calls_follows_both_sides_of_those_alone():
    body = FOLLOWED["a gate a counter opens late"][0]
    for calls, reached in ((255, False), (256, True)):
        _, at, facts = _certified(body, calls=calls)
        assert (at["x"] in facts.executed) is reached
        assert facts.certificates[0]["scope"] == {"calls": calls}


def test_a_stored_answer_bounds_a_byte_by_its_bits():
    _, at, facts = _certified("LDA $C020\nAND #$81\nSTA {a}")
    assert facts.cells[at["a"]] == (0x00, 0x01, 0x80, 0x81)


@pytest.mark.parametrize("calls", [None, 50])
def test_an_entry_that_loads_no_input_is_certified_as_without(calls):
    body = "INC {lo}\nLDA {lo}\nAND #3\nTAX\nLDA {tab},X\nSTA {a}\nSTA $C020"
    assert _certified(body, calls=calls)[2] == _certified(body, calls=calls, inputs=())[2]


@pytest.mark.parametrize("calls", [None, 600])
@pytest.mark.parametrize(
    "body",
    ["INC {lo}\nBNE on\nstop: JMP stop\non: NOP", "LDA $01F0\nSTA {a}\nINC $01F0"],
    ids=["a call that never ends", "state on the stack"],
)
def test_an_entry_that_loads_no_input_is_refused_as_without(body, calls):
    said = []
    for inputs in ((), INPUTS):
        try:
            said.append(_certified(body, calls=calls, inputs=inputs)[2])
        except runfacts.Unproven as e:
            said.append((type(e), str(e)))
    assert said[0] == said[1]


def test_the_states_of_a_song_set_join():
    img, at = assemble(f"play: {FOLLOWED['a call later'][0]}{TAIL}")
    other = bytearray(img)
    other[at["a"]] = 7
    states = [bytes(img), bytes(other)]
    facts = runfacts.certify(states, at["play"], (IO,), inputs=INPUTS)
    assert len(facts.certificates) == len(facts.states) == 2
    assert facts.assumed[:-1] == runfacts.ASSUMED and "input" in facts.assumed[-1]
    assert runfacts.certify_entry(states, at["play"], (IO,), inputs=INPUTS).edges == facts.edges


def test_inputs_are_of_a_flat_address_space():
    with pytest.raises(ValueError, match="flat"):
        runfacts.certify([bytes(0x10000)], 0x1000, (IO,), machine=object(), inputs=INPUTS)


@pytest.mark.parametrize(
    "wait",
    [
        "",
        "wait: LDA $C021\nBPL wait\n",
        "INC {c}\nLDA {c}\nCMP #3\nBNE go\nwait: LDA $C021\nBPL wait\ngo: ",
    ],
)
def test_synth_takes_the_sides_no_call_does(wait):
    """The frontier of certified calls that load an input, though no answer the image holds
    ends the wait."""
    body = (
        f"NOP\n{wait}LDA $C020\nSTA $C001\nLDA {{d}}\nBEQ on\nx: STA $C002\non: LDA #0\nSTA {{d}}"
    )
    img, at, facts = _certified(body)
    got = synth.synth([bytes(img)], at["play"], (IO,), facts, quiet=True)
    assert at["x"] not in facts.executed
    [side] = [s for s in got.sides if s.target == at["x"]]
    assert side.outcome == "unreachable"
