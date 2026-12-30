import io

import coverage
from deity_informant_analysis.vsa.smc import Writer, analyze
from helpers import assemble_image

from deity_informant_evidence.coverage import CoverageMPU, call
from deity_informant_evidence.coverage.obligations import (
    check,
    obligation_rows,
    obligations,
    write_obligations,
)
from deity_informant_evidence.coverage.report import held, write_data

ORG = 0x0800


def test_jsr_push_overwrites_stack_code():
    mem, lb = assemble_image(["LDX #$81", "TXS", "jsr:", "JSR $0900", "JMP $0180"])
    mem[0x0900] = 0x60
    mem[0x0182:0x0185] = [0x4C, 0x85, 0x01]
    mem[0x0185:0x0188] = [0x4C, 0x85, 0x01]
    smc = analyze(mem, [ORG])
    jsr = lb["jsr"]
    assert smc.writers[jsr] == Writer(frozenset({0x0180, 0x0181}), frozenset({0x05, 0x08}))
    assert smc.starts[0x0180] == {0x05} and smc.cells[0x0180].writers == {jsr: False}
    mpu = CoverageMPU(memory=mem.tolist(), pc=ORG)
    while mpu.pc != 0x0185:
        mpu.step()
    assert {(jsr, 0x0180, 0x0180), (jsr, 0x0181, 0x0180)} <= mpu.cov.defuse
    assert (0x0180, 0x0805) in mpu.cov.variants and check(smc, mpu.cov) == []


def _held(smc, cov):
    return [(ob, held(rows, cov).any()) for ob, rows in obligation_rows(smc)]


def _percent(path, cov, work):
    data = work / ".cov6502"
    write_data(cov, str(path), data_file=str(data))
    rc = work / "rc"
    rc.write_text("[run]\nplugins = deity_informant_evidence.coverage.plugin\nbranch = True\n")
    c = coverage.Coverage(data_file=str(data), config_file=str(rc))
    c.load()
    return c.report(morfs=[str(path)], file=io.StringIO())


def _toggle():
    mem, _ = assemble_image(
        [
            "CMP #$00",
            "BEQ $080B",
            "LDA #$20",
            "STA $0811",
            "BNE $0810",
            "LDA #$28",
            "STA $0811",
            "JMP $0830",
        ]
    )
    mem[0x0820] = mem[0x0828] = 0x60
    return mem


def test_toggle_variant_obligations(tmp_path):
    mem = _toggle()
    smc = analyze(mem, [ORG], preempted=())
    obs = obligations(smc)
    assert [(o.kind, o.writer, o.value) for o in obs] == [
        ("def", 0x0806, -1),
        ("def", 0x080D, -1),
        ("value", -1, 0x20),
        ("value", -1, 0x28),
    ]
    mpu = CoverageMPU(memory=mem.tolist())
    call(mpu, ORG, a=1)
    one = [h for _, h in _held(smc, mpu.cov)]
    assert one == [True, False, True, False]
    path = write_obligations(smc, tmp_path / "toggle.txt")
    assert _percent(path, mpu.cov, tmp_path) == 50.0
    call(mpu, ORG, a=0)
    assert all(h for _, h in _held(smc, mpu.cov)) and check(smc, mpu.cov) == []
    assert _percent(path, mpu.cov, tmp_path) == 100.0


def test_image_variant_obligation():
    mem, _ = assemble_image(["LDA #$40", "STA $0807", "RTS", "LDA #$07", "RTS"])
    smc = analyze(mem, [ORG, 0x0806])
    assert smc.cells[0x0807].variants == {0x07, 0x40}
    mpu = CoverageMPU(memory=mem.tolist())
    call(mpu, 0x0806)
    assert [h for _, h in _held(smc, mpu.cov)] == [False, True, False]
    call(mpu, ORG)
    call(mpu, 0x0806)
    assert all(h for _, h in _held(smc, mpu.cov))
