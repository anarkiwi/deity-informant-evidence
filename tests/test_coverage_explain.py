from helpers import assemble_image

from deity_informant_evidence.coverage import FALLTHRU, CoverageMPU
from deity_informant_evidence.explain import (
    Constant,
    TraceMPU,
    explain,
    format_explanations,
    slice_of,
)

ORG = 0x0800


def _trace(mem, end, hook=None, mpu=None):
    mpu = mpu or TraceMPU(memory=mem.tolist(), pc=ORG)
    for _ in range(64):
        if mpu.pc == end:
            return mpu
        if hook:
            hook(mpu)
        mpu.step()
    raise AssertionError("did not reach $%04X" % end)


def _last(mpu, pc):
    return max(i for i, r in enumerate(mpu.trace) if r[0] == pc)


def test_slice_registers_and_flags():
    mem, lb = assemble_image(["LDX #$03", "DEX", "TXA", "CMP #$02", "br:", "BEQ $0808"])
    mpu = _trace(mem, lb["end"])
    inputs, consts, pcs, writers = slice_of(mpu.trace, _last(mpu, lb["br"]))
    assert not inputs and not writers
    assert consts == {Constant(ORG, "X")} and pcs == {ORG, ORG + 2, ORG + 3, ORG + 4, lb["br"]}


def test_slice_memory_inputs_and_writers():
    mem, lb = assemble_image(
        ["CLC", "LDA $10", "ADC $11", "st:", "STA $20", "LDA $20", "br:", "BNE $080B"],
        _10=3,
        _11=4,
    )
    mpu = _trace(mem, lb["end"])
    inputs, consts, _, writers = slice_of(mpu.trace, _last(mpu, lb["br"]))
    assert inputs == {0x10: 3, 0x11: 4, "D": None} and consts == {Constant(ORG, "C")}
    assert writers == {0x20: {lb["st"]}}


def test_slice_follows_written_operands_only():
    mem, lb = assemble_image(
        ["LDA #$34", "w:", "STA $0806", "ld:", "LDA $1200", "br:", "BEQ $080A"], _1234=0
    )
    mpu = _trace(mem, lb["end"])
    inputs, consts, _, writers = slice_of(mpu.trace, _last(mpu, lb["br"]))
    assert inputs == {0x1234: 0} and writers == {lb["ld"] + 1: {lb["w"]}}
    assert consts == {Constant(ORG, "A")}


def test_slice_driver_and_initial_registers():
    mem, lb = assemble_image(["NOP", "TXA", "STY $30", "LDA $30", "br:", "BEQ $0808"])

    def poke(mpu):
        if mpu.pc == ORG + 1:
            mpu.y = 9

    mpu = TraceMPU(memory=mem.tolist(), pc=ORG)
    mpu.x = 7
    _trace(mem, lb["end"], poke, mpu)
    _, consts, _, _ = slice_of(mpu.trace, _last(mpu, lb["br"]))
    assert consts == {Constant(None, "Y")}
    inputs, _, _, _ = slice_of(mpu.trace, _last(mpu, ORG + 1), ("A",), mpu._vm.initial)
    assert inputs == {"X": 7}


def test_slice_through_interrupt_restores_flags():
    mem, lb = assemble_image(
        ["LDA #$00", "main:", "NOP", "br:", "BEQ $0805"],
        _0900=0xA9,
        _0901=0x01,
        _0902=0x40,
        _FFFF=0x09,
    )
    mpu = TraceMPU(memory=mem.tolist(), pc=ORG)
    mpu.step()
    mpu.irq()
    mpu.irq()
    _trace(mem, lb["br"] + 2, mpu=mpu)
    inputs, consts, pcs, _ = slice_of(mpu.trace, _last(mpu, lb["br"]))
    assert consts == {Constant(ORG, "Z"), Constant(ORG, "N")} and 0x0900 not in pcs
    assert 0x0902 in pcs and "SP" in inputs


def test_explain_hand_program_text():
    mem, lb = assemble_image(["LDA $10", "br:", "BEQ $0805", "NOP"], _10=5)

    def run(mpu):
        mpu.memory = mem.tolist()
        mpu.pc = ORG
        _trace(mem, lb["end"], mpu=mpu)

    mpu = CoverageMPU()
    run(mpu)
    out = explain(run, mpu.cov, symbols={"start": ORG, "val": 0x10}, progress=True)
    assert [(e.branch, e.direction, e.inputs) for e in out] == [(lb["br"], FALLTHRU, {0x10: 5})]
    assert str(out) == "start+2: only fallthrough (record 1)\n  input    val = $05\n"
    assert format_explanations([]) == ""
    assert "$0010" in format_explanations(out)
