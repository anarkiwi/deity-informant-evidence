"""Random routines certified for every call and held against calls played: whatever a played call
does that the certified facts lack is a false proof (docs/planned.md, *Fuzzing*).

python tools/fuzz_facts.py SEEDS [--shape steps|voices|stacks|answers]
    [--proof forever|mapped|synth|answers]
    [--first N] [--calls N] [--streams N] [--limit N] [--states N]
    [--workers N] [--seconds S] [--show]

``--workers`` seeds are checked at once, each for ``--seconds`` at most: one cut off is named
and is no pass. ``--show`` prints the source of each routine falsely proven. The exit status is
1 where one is.
"""

import argparse
import collections
import itertools
import multiprocessing
import pathlib
import random
import sys
import time
from multiprocessing import connection

import numpy as np
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from tqdm import tqdm

from deity_informant_evidence import banked, runfacts, synth
from deity_informant_evidence.layout import access_fields
from deity_informant_evidence.provenance import State

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tests"))

# pylint: disable-next=wrong-import-position,wrong-import-order,import-error
import progs

#: The bytes a routine keeps from call to call.
STATE = [f"s{i}" for i in range(6)]
FIELDS = ("accesses", "slots", "bases", "cells", "fetches")
MAPPED = ("bank_accesses", "bank_fetches", "bank_values", "bank_bases", "bank_jumps", "banks")


def _carry(rng, new, s, t):
    k = new()
    return [f"INC {s}", f"BNE {k}", f"INC {t}", f"{k}: LDA {t}"]


def _masked(rng, new, s, t):
    return [f"LDA {s}", f"AND #{rng.choice((1, 3, 7))}", "TAX", f"LDA {t}", "AND tbl,X"]


#: Each step's lines, given the source of randomness, of labels, and two bytes of state.
STEPS = (
    lambda rng, new, s, t: [f"INC {s}"],
    _carry,
    _masked,
    lambda rng, new, s, t: [f"LDY {s}"],
    lambda rng, new, s, t: ["TYA", f"AND #{1 << rng.randrange(8)}"],
    lambda rng, new, s, t: [f"LDA {s}", f"EOR {t}"],
    lambda rng, new, s, t: ["CLC", f"ADC {s}", f"STA {t}"],
    lambda rng, new, s, t: [f"LDA {s}", f"AND {t}"],
    lambda rng, new, s, t: [f"DEC {s}", f"LDA {s}"],
    lambda rng, new, s, t: ["LSR A", "ORA tbl"],
    lambda rng, new, s, t: [f"CPY #{rng.randrange(256)}"],
    lambda rng, new, s, t: [f"LDA {s}", f"CMP #{rng.randrange(256)}"],
)


def _body(rng, depth, new, among=STEPS):
    """Random steps, some of them under a branch on what the last one left."""
    out = []
    for _ in range(rng.randrange(2, 6)):
        out += rng.choice(among)(rng, new, *rng.choices(STATE, k=2))
        if depth and rng.random() < 0.6:
            k = new()
            out += [f"{rng.choice(('BNE', 'BEQ', 'BCC', 'BMI'))} {k}"]
            out += _body(rng, depth - 1, new, among)
            out += [f"{k}: STA $C0{rng.randrange(256):02X}"]
    return out


def _labels():
    count = itertools.count()
    return lambda: f"L{next(count)}"


def steps(seed):
    """A body of :data:`STEPS`, then in most routines a loop, which calls are cut at."""
    rng, new = random.Random(seed), _labels()
    lines = ["play: CLD", *_body(rng, 2, new)]
    if rng.random() < 0.6:
        kept = [f for f in STEPS if f is not _masked]
        lines += ["LDX #1", "loop: STX $C000", *_body(rng, 1, new, kept)]
        lines += ["DEX", "BMI out", "JMP loop", "out: RTS"]
    else:
        lines += ["RTS"]
    lines += ["tbl: .byte " + ",".join(str(rng.choice((1, 2, 3, 4, 64, 128))) for _ in range(8))]
    return "\n".join(lines + [f"{s}: .byte {rng.randrange(256)}" for s in STATE])


#: What a voice does where a test of some voice's cell passes: ``own`` its own byte, ``src``
#: the byte tested, ``out`` an output, ``k`` a value.
ACTIONS = (
    "LDA {own}/EOR #1/STA {own}",
    "INC {own}",
    "LDA #{k}/STA {own}",
    "LDA {src}/STA {own}",
    "LDA {src}/STA {out}",
    "LDA {own}/PHA/LDA {src}/STA {out}/PLA/STA {out}",
    "INC {imm}+1",
    "STA {out}",
)
TESTS = (
    "LDA {src}/AND #{bit}/BEQ {skip}",
    "LDA {src}/CMP #{k}/BNE {skip}",
    "LDA {src}/CMP #{k}/BCC {skip}",
    "LDA {src}/EOR {own}/AND #{bit}/BEQ {skip}",
)


def _voice(rng, new, i, cells):
    """Voice ``i``: its counter stepped, one of a period or of two bytes, then its tests."""
    skip = new()
    if rng.random() < 0.7:
        step = f"LDY c{i}/INY/CPY #{rng.randrange(3, 252)}/BNE {skip}/LDY #0/{skip}: STY c{i}"
    else:
        step = f"INC c{i}/BNE {skip}/INC h{i}/{skip}: LDA h{i}"
    lines = [step]
    for _ in range(rng.randrange(1, 4)):
        skip = new()
        given = {
            "src": rng.choice(cells),
            "own": f"t{i}",
            "imm": f"imm{i}",
            "out": f"$C0{rng.randrange(1, 256):02X}",
            "k": rng.randrange(256),
            "bit": 1 << rng.randrange(8),
            "skip": skip,
        }
        lines += [rng.choice(TESTS).format(**given), rng.choice(ACTIONS).format(**given)]
        lines += [f"{skip}: LDA {rng.choice(cells)}"]
    return "/".join([*lines, f"imm{i}: LDA #{rng.randrange(256)}", f"STA $C0{i:02X}"]).split("/")


def voices(seed):
    """Voices run by a loop, each stepping cells of its own and reading the others': units
    whose joint period is mostly past every limit, so each is closed over its links."""
    rng, new = random.Random(seed), _labels()
    n = rng.randrange(2, 4)
    cells = [f"{k}{i}" for i in range(n) for k in "cht"]
    kept = rng.random() < 0.3
    lines = ["play: CLD", *([f"LDA {rng.choice(cells)}", "PHA"] if kept else [])]
    lines += [f"LDX #{n - 1}", "loop: STX $C000"]
    for i in range(n):
        past = new()
        lines += [f"CPX #{i}", f"BEQ v{i}", f"JMP {past}"]
        lines += [f"v{i}: NOP", *_voice(rng, new, i, cells), "JMP next", f"{past}: NOP"]
    lines += ["next: DEX", "BMI out", "JMP loop", "out: NOP"]
    if kept:
        lines += ["PLA", f"CMP #{rng.randrange(256)}", "BNE done", "STA $C0FE", "done: NOP"]
    return "\n".join([*lines, "RTS", *(f"{c}: .byte 0" for c in cells)])


def stacks(seed):
    """Pushes and calls at a stack pointer taken from a counter's bits, the bytes about it
    cleared before and tested after by their addresses."""
    rng, new = random.Random(seed), _labels()
    lines = ["play: CLD", "TSX", "STX keep", *_carry(rng, new, "s0", "s1"), "LDA #0"]
    lines += [f"STA $01{a:02X}" for a in range(0x7C, 0x88)]
    for _ in range(rng.randrange(1, 4)):
        skip = new()
        lines += [f"LDA {rng.choice(STATE[:2])}", *["LSR A"] * rng.randrange(8)]
        lines += [f"AND #{rng.choice((1, 2, 3, 4))}", "ORA #$80", "TAX", "TXS"]
        lines += [f"LDA #{rng.randrange(1, 256)}", *rng.choice((["PHA"], ["PHA", "PHA", "PLA"]))]
        lines += rng.choice(([], ["JSR sub"])) + ["LDX keep", "TXS"]
        lines += [f"LDA $01{rng.randrange(0x7E, 0x86):02X}", f"BEQ {skip}"]
        lines += [f"STA $C0{rng.randrange(256):02X}", f"{skip}: NOP"]
    lines += ["RTS", "sub: RTS", "keep: .byte 0"]
    return "\n".join(lines + [f"{s}: .byte {rng.randrange(256)}" for s in STATE[:2]])


#: The bytes of the I/O page an answer comes from, any value at each load.
INPUTS = (0xC020, 0xC022)


def _delay(rng, new, s, t):
    """An input passed on by one byte a call."""
    chain = rng.sample(STATE, rng.randrange(2, 5))
    moves = [x for a, b in zip(chain[1:], chain) for x in (f"LDA {a}", f"STA {b}")]
    return [*moves, "LDA $C020", f"STA {chain[-1]}", f"LDA {chain[0]}"]


def _await(rng, new, s, t):
    k = new()
    return [f"{k}: LDA $C021", f"{rng.choice(('BMI', 'BEQ'))} {k}"]


#: Steps on what an input answers.
ANSWERS = (
    _delay,
    _await,
    lambda rng, new, s, t: ["LDA $C020", f"STA {s}"],
    lambda rng, new, s, t: ["LDA $C020", f"AND #{1 << rng.randrange(8)}"],
    lambda rng, new, s, t: ["LDA $C021", f"CMP {s}"],
    lambda rng, new, s, t: [f"LDA {t}", "AND $C020"],
    lambda rng, new, s, t: [f"LDA {t}", "ORA $C021"],
    lambda rng, new, s, t: ["LDA $C020", "CLC", f"ADC {s}", f"STA {t}"],
    lambda rng, new, s, t: ["LDA $C020", "PHA", f"LDA {s}", "PLA"],
    lambda rng, new, s, t: ["BIT $C021"],
)


def _once(rng, new):
    """A byte an answer picks in the first call alone, tested once a counter has run a while."""
    skip, other, on = new(), new(), new()
    lines = ["LDA done", f"BNE {skip}", "INC done", "LDA $C020", f"BMI {other}", "INC kept"]
    lines += [f"{other}: INC kept", f"{skip}: INC when", "LDA when"]
    lines += [f"CMP #{rng.randrange(1, 9)}", f"BNE {on}", "LDA kept", "CMP #2", f"BNE {on}"]
    return [*lines, f"STA $C0{rng.randrange(0x30, 256):02X}", f"{on}: LDA kept"]


def answers(seed):
    """Bodies of :data:`STEPS` and of :data:`ANSWERS`, an input's answer stored, tested, carried,
    pushed, written into an operand, held against counters and, seldom, an index."""
    rng, new = random.Random(seed), _labels()
    lines = ["play: CLD"]
    among = tuple(f for f in STEPS if f is not _masked) + ANSWERS * 2
    for _ in range(rng.randrange(1, 4)):
        lines += _body(rng, 1, new, among)
    if rng.random() < 0.5:
        k = new()
        lines += ["LDA $C020", f"STA {k}+1", f"{k}: LDA #0", f"STA {rng.choice(STATE)}"]
    if rng.random() < 0.1:
        lines += ["LDA $C020", "AND #7", "TAX", "LDA tbl,X", "STA $C002"]
    if rng.random() < 0.2:
        lines += _once(rng, new)
    lines += ["RTS", "tbl: .byte " + ",".join(str(1 << k) for k in range(8))]
    lines += [f"{s}: .byte 0" for s in ("done", "kept", "when")]
    return "\n".join(lines + [f"{s}: .byte {rng.randrange(256)}" for s in STATE])


SHAPES = {"steps": steps, "voices": voices, "stacks": stacks, "answers": answers}


def lacks(facts, played, fields=FIELDS):
    """How many of each kind of fact ``played`` holds that ``facts`` bounds and lacks."""
    out = {"edges": len(played.edges - facts.edges)}
    for name in fields:
        held, seen = getattr(facts, name), getattr(played, name)
        bounded = held.keys() if name in ("cells", "fetches") else seen.keys()
        out[name] = sum(len(set(seen[k]) - set(held.get(k, ()))) for k in bounded if k in seen)
    if facts.scratch is not None:
        out["scratch"] = len(facts.scratch & set(played.certificates[0]["own"]["live"]))
    return {k: v for k, v in out.items() if v}


def _forever(image, pc, args):
    """A flat certificate for every call against calls played."""
    facts = runfacts.certify([image], pc, (progs.IO,), args.limit)
    rec = facts.certificates[0]
    played = runfacts.certify([image], pc, (progs.IO,), calls=rec["calls"] + args.calls)
    return rec["exact"]["by"], lacks(facts, played)


def _drawn(image, pc, calls, rng):
    """``(edges, accesses, stored, live)`` of ``calls`` calls, each load of an input drawn:
    ``stored`` ``(address, value)`` of each store and ``live`` what a call loads before storing."""
    mpu, stored = MPU(memory=NativeMemory(bytearray(image))), set()
    draw = iter(rng.integers(0, 256, 1 << 20).tolist())
    mpu.memory.subscribe_to_read(range(*INPUTS), lambda _: next(draw))
    mpu.memory.subscribe_to_write(range(0x1000, 0x2000), lambda a, v: stored.add((a, v)))
    edges, accesses, live = set(), set(), set()
    for _ in range(calls):
        ran, log = mpu.run_to_rts_accesses(pc, 0, 1_000_000)
        at = np.asarray(ran.pc, np.int64).tolist()
        edges.update(zip(at[:-1], at[1:]))
        pcs, store, ea = access_fields(np.asarray(log, np.int64))
        done = set()
        for q, w, a in zip(pcs.tolist(), store.astype(bool).tolist(), ea.tolist()):
            accesses.add((q, w, a))
            if w:
                done.add(a)
            elif a not in done:
                live.add(a)
    return edges, accesses, stored, live


def _answers(image, pc, args, seed):
    """A certificate for every call whatever its inputs answer against calls played, each of
    ``args.streams`` runs under answers of its own."""
    facts = runfacts.certify([image], pc, (progs.IO,), args.limit, inputs=(INPUTS,))
    rng, out = np.random.default_rng(seed), collections.Counter()
    bound = {**facts.cells, **facts.fetches}
    for _ in range(args.streams):
        edges, accesses, stored, live = _drawn(image, pc, args.calls, rng)
        out["edges"] += len(edges - facts.edges)
        out["accesses"] += sum(a not in facts.accesses.get((q, w), ()) for q, w, a in accesses)
        out["values"] += sum(a in bound and v not in bound[a] for a, v in stored)
        out["scratch"] += len(live & facts.scratch)
    return facts.certificates[0]["exact"]["by"], {k: v for k, v in out.items() if v}


def _mapped(image, pc, args, cut=None):
    """A mapped certificate for every call against calls played."""
    machine = banked.Map(io={(7, progs.IO[0]): progs.IO[1] - progs.IO[0]}, cut=cut)
    facts = banked.certify([image], pc, (), machine, args.limit, None)
    rec = facts.certificates[0]
    played = banked.certify([image], pc, (), machine, args.limit, rec["calls"] + args.calls)
    return rec["method"], lacks(facts, played, MAPPED)


def _synthetic(image, pc, args, seed):
    """The sides synth calls unreachable against single calls from random states: any register,
    each stored byte any value its stored bits hold."""
    facts = runfacts.certify([image], pc, (progs.IO,), args.limit)
    got = synth.synth([State(0, image, (), ())], pc, (progs.IO,), facts, quiet=True)
    shut = {(s.branch, s.target) for s in got.sides if s.outcome == "unreachable"}
    if not shut:
        return "no side unreachable", {}
    rng, taken = np.random.default_rng(seed), set()
    held = {
        a: np.flatnonzero([b >> v & 1 for v in range(256)]) for a, b in got.evidence.held.items()
    }
    for _ in range(args.states):
        state = bytearray(image)
        for a, vs in held.items():
            state[a] = rng.choice(vs)
        regs = rng.integers(0, 256, 2).tolist()
        pcs, _, _ = synth._run(
            bytes(state), (*regs, int(rng.integers(256)) & 0xC3 | 0x20), pc, 20000
        )
        taken |= shut & set(zip(pcs[:-1].tolist(), pcs[1:].tolist()))
    return "unreachable", {"sides": len(taken)} if taken else {}


def check(shape, proof, seed, args):
    """``(how, lacking)`` of routine ``seed`` of ``shape``: the argument it is proven by, None
    where it is refused, and what of the calls played its ``proof`` lacks."""
    img, labels = progs.assemble(SHAPES[shape](seed))
    image, pc = bytes(img), labels["play"]
    try:
        if proof == "synth":
            return _synthetic(image, pc, args, seed)
        if proof == "answers":
            return _answers(image, pc, args, seed)
        if proof == "mapped":
            return _mapped(image, pc, args, labels.get("loop"))
        return _forever(image, pc, args)
    except runfacts.Unproven:
        return None, {}


def parsed(argv=None):
    """The arguments of the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("seeds", type=int)
    ap.add_argument("--shape", choices=SHAPES, default="steps")
    ap.add_argument("--proof", choices=("forever", "mapped", "synth", "answers"), default="forever")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--calls", type=int, default=60000)
    ap.add_argument("--limit", type=int, default=1 << 17)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--states", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=float("inf"))
    ap.add_argument("--show", action="store_true")
    return ap.parse_args(argv)


def checked(seeds, args):
    """``(seed, how, lacking)`` of each of ``seeds`` as :func:`check` gives it, each checked in a
    process of its own, ``args.workers`` at once; ``how`` is ``"cut off"`` past ``args.seconds``.
    """
    fork, todo, running = multiprocessing.get_context("fork"), iter(seeds), {}

    def told(pipe, seed):
        pipe.send(check(args.shape, args.proof, seed, args))

    while True:
        for seed in itertools.islice(todo, args.workers - len(running)):
            here, there = fork.Pipe(duplex=False)
            process = fork.Process(target=told, args=(there, seed))
            process.start()
            there.close()
            running[here] = process, seed, time.monotonic() + args.seconds
        if not running:
            return
        left = max(0, min(end for _, _, end in running.values()) - time.monotonic())
        ready = connection.wait(running, None if left == float("inf") else left)
        late = [p for p, (*_, end) in running.items() if end <= time.monotonic() and p not in ready]
        for pipe in [*ready, *late]:
            process, seed, _ = running.pop(pipe)
            if pipe in late:
                process.kill()
            got = ("cut off", {}) if pipe in late else pipe.recv()
            process.join()
            yield seed, *got


def main(argv=None):
    """Check each seed; print each false proof and each seed cut off, then how many routines each
    argument proved."""
    args = parsed(argv)
    tally, false = collections.Counter(), 0
    tqdm.monitor_interval = 0  # no thread for a fork to copy a held lock of
    seeds = range(args.first, args.first + args.seeds)
    for seed, how, bad in tqdm(checked(seeds, args), "fuzz", len(seeds), unit="routine"):
        tally[how or "refused"] += 1
        if how == "cut off":
            print(f"seed {seed}: not finished in {args.seconds:g} seconds", flush=True)
        if bad:
            false += 1
            print(f"seed {seed}: false by {how}, lacks {bad}", flush=True)
            if args.show:
                print(SHAPES[args.shape](seed))
    print(dict(tally), "false", false)
    return bool(false)


if __name__ == "__main__":
    sys.exit(main())
