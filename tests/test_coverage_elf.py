"""DWARF statement mapping for a short program assembled with Jennings."""

import subprocess

import pytest
from jennings.assembler import Assembler

from deity_informant_evidence.coverage import CoverageMPU
from deity_informant_evidence.coverage.elf import line_starts, load_elf, write_sidecars
from deity_informant_evidence.coverage.plugin import load_sidecar


@pytest.mark.parametrize("version", [4, 5])
def test_instruction_rows_and_arcs(tmp_path, version):
    asm = Assembler(CoverageMPU())
    program = ["LDA #$01", "BEQ $1005", "NOP", "RTS"]
    src = tmp_path / "program.s"
    src.write_text("\n".join(program), encoding="ascii")
    rows = [f'.file 1 "{src.name}"', ".text", ".globl start", "start:"]
    pc = 0x1000
    for line, statement in enumerate(program, 1):
        code = asm.assemble(statement, pc)
        rows.extend([f".loc 1 {line} view .L{line}", ".byte " + ",".join(map(str, code))])
        pc += len(code)
    subprocess.run(
        ["as", f"--gdwarf-{version}", "-o", "test.o"],
        cwd=tmp_path,
        input="\n".join(rows) + "\n",
        text=True,
        check=True,
    )
    subprocess.run(
        ["ld", "-N", "-e", "start", "-Ttext", "0x1000", "-o", "test.elf", "test.o"],
        cwd=tmp_path,
        check=True,
    )
    elf = tmp_path / "test.elf"
    image, symbols = load_elf(elf)
    assert symbols["start"] == 0x1000
    assert image[0x1000:pc].tolist() == [0xA9, 1, 0xF0, 1, 0xEA, 0x60]
    assert line_starts(elf, image) == {
        addr: (str(src), n) for n, addr in enumerate((0x1000, 0x1002, 0x1004, 0x1005), 1)
    }
    assert write_sidecars(elf, ["start"]) == [str(src)]
    assert load_sidecar(src)["arcs"].tolist() == [[-1, 1], [1, 2], [2, 3], [2, 4], [3, 4], [4, -4]]
    assert not write_sidecars(elf, root=tmp_path / "absent")
