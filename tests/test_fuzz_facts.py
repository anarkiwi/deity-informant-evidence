"""Fixed ranges of :mod:`fuzz_facts` routines, by shape and proof: none is falsely proven, and
the arguments each range is for are reached."""

import collections
import pathlib
import sys
import time

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))

import fuzz_facts  # pylint: disable=wrong-import-position

#: Per shape and proof: the seeds, how many a test takes, the calls observed at most, and the
#: arguments they reach.
RANGES = {
    ("steps", "forever"): (200, 25, 1 << 17, {"determinism", "taint"}),
    ("voices", "forever"): (50, 25, 1 << 15, {"congruence", "sandwich"}),
    ("stacks", "forever"): (25, 25, 1 << 17, {"taint"}),
    ("answers", "answers"): (100, 25, 20000, {"states"}),
    ("steps", "mapped"): (25, 25, 1 << 15, {"banked"}),
    ("steps", "synth"): (25, 25, 1 << 15, {"unreachable"}),
}


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "shape,proof,first",
    [(*k, i) for k, (n, step, *_) in RANGES.items() for i in range(0, n, step)],
)
def test_no_proof_is_false(shape, proof, first):
    _, step, limit, reached = RANGES[shape, proof]
    given = ["0", "--shape", shape, "--proof", proof, "--limit", str(limit)]
    args = fuzz_facts.parsed([*given, "--calls", str(min(limit, 60000))])
    if proof == "answers":
        args.streams = 0
        assert any(
            fuzz_facts.check(shape, proof, seed, args)[0] in reached
            for seed in range(first, first + step)
        )
        return
    got = {s: fuzz_facts.check(shape, proof, s, args) for s in range(first, first + step)}
    assert not {seed: how for seed, how in got.items() if how[1]}
    assert reached & collections.Counter(how for how, _ in got.values()).keys()


@pytest.mark.parametrize("seed", range(RANGES["answers", "answers"][0]))
def test_input_streams(seed):
    """Replay every generated input routine independently against its certificate."""
    _, _, limit, reached = RANGES["answers", "answers"]
    args = fuzz_facts.parsed(["0", "--calls", str(limit), "--limit", str(limit)])
    method, missing = fuzz_facts.check("answers", "answers", seed, args)
    assert method is None or method in reached
    assert not missing


def test_a_lack_is_told_and_fails(monkeypatch, capsys):
    monkeypatch.setattr(fuzz_facts, "lacks", lambda *_: {"edges": 1})
    assert fuzz_facts.main(["2", "--calls", "10", "--show"]) == 1
    assert "false by" in capsys.readouterr().out


def test_a_seed_past_its_time_is_named_and_the_rest_are_checked(monkeypatch, capsys):
    def stalls(_shape, _proof, seed, _args):
        time.sleep(600 * (seed == 1))
        return "taint", {}

    monkeypatch.setattr(fuzz_facts, "check", stalls)
    assert fuzz_facts.main(["4", "--workers", "2", "--seconds", "2"]) == 0
    out = capsys.readouterr().out
    assert "seed 1: not finished in 2 seconds" in out and "'taint': 3" in out


def test_an_unreachable_side_taken_is_a_lack(monkeypatch):
    """The random states are run: with every side called unreachable, some is taken."""
    real = fuzz_facts.synth.synth

    def shut(*args, **kwargs):
        got = real(*args, **kwargs)
        sides = [s._replace(outcome="unreachable") for s in got.sides]
        return got._replace(sides=sides)

    monkeypatch.setattr(fuzz_facts.synth, "synth", shut)
    args = fuzz_facts.parsed(["0", "--proof", "synth"])
    assert any(fuzz_facts.check("steps", "synth", seed, args)[1] for seed in range(5))


def test_a_side_left_out_is_a_lack(monkeypatch):
    """The facts of one constant answer lack what others do."""
    real = fuzz_facts.runfacts.certify

    def constant(states, pc, volatile, limit, inputs=(), **kw):
        del inputs, volatile
        return real(states, pc, (), limit, **kw)

    monkeypatch.setattr(fuzz_facts.runfacts, "certify", constant)
    args = fuzz_facts.parsed(["0", "--proof", "answers", "--limit", "20000", "--calls", "300"])
    got = [fuzz_facts.check("answers", "answers", seed, args) for seed in range(20)]
    assert any(lack for _, lack in got)
