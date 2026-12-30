"""Evidence handling on a small independent address space."""

import pytest
from msgspec.structs import replace

import deity_informant_ir as ir
from deity_informant_evidence.core import observe, require_certificate
from deity_informant_evidence.core import observation, origins, paths, proof, records

PC = ir.Address("code", 0)
SITE = ir.Site(PC, "primary", 0)
EVENT = ir.Event("second", SITE, "start")
CERT = ir.CertifiedFacts("a" * 64, (EVENT,))
SCOPE = ir.Scope(
    "abstract",
    "b" * 64,
    (ir.State("first", "c" * 64), ir.State("second", "d" * 64)),
    (ir.Entry(PC, (ir.Binding(0, (0,)),)),),
    (),
    (ir.Address("device", 0),),
    "primary",
    "keyboard",
    "reset",
    "none",
    ir.Finite((1, 2)),
)
SNAPSHOT = ir.Snapshot(
    version=ir.VERSION,
    scope=SCOPE,
    graph=ir.Graph("e" * 64, (ir.Instruction(SITE, (ir.Span(PC, 1),), (), ()),), ()),
    evidence=(
        CERT,
        ir.SyntheticResult("second", (), 1, (), (EVENT,)),
        ir.PathFacts(CERT.certificate, (), (EVENT,)),
    ),
    results=(),
    correspondence=(),
)


class Driver:
    def execute(self, scope, states):
        assert scope == SCOPE
        assert tuple(state.label for state in states) == ("first", "second")
        return [EVENT, EVENT]


def test_scope_and_event_order_round_trip():
    result = observe(SNAPSHOT, Driver())
    restored = ir.decode(ir.encode(result))
    assert restored.evidence == (*SNAPSHOT.evidence, ir.Observation((EVENT, EVENT)))
    assert require_certificate(SNAPSHOT, restored, restored.evidence[0]) == CERT
    for other in (*restored.evidence[1:], replace(CERT, events=())):
        with pytest.raises(ValueError, match="certified"):
            require_certificate(SNAPSHOT, restored, other)


@pytest.mark.parametrize(
    "change",
    [
        {"states": SCOPE.states[::-1]},
        {"entries": (ir.Entry(PC, ()),)},
        {"horizon": ir.Finite((2, 1))},
        {"mapping": "overlay"},
        {"sensitive": ()},
        {"image": "f" * 64},
    ],
)
def test_stale_certificate(change):
    with pytest.raises(ValueError, match="different scope"):
        require_certificate(replace(SNAPSHOT, scope=replace(SCOPE, **change)), SNAPSHOT, CERT)


def test_observation_union_and_projection():
    first = observation.Facts(
        starts=[1], banks={1: [3]}, bank_edges=[(1, 3, 2, 5)], writes={2: [1]}
    )
    second = observation.Facts(starts=[2], banks={2: [5]}, writes={2: [0]})
    combined = observation.Facts.loads(first.union(second).dumps())
    assert combined.writes == {2: [0, 1]}
    assert combined.for_bank(3).starts == [1]
    assert combined.for_bank(5).starts == [2]


def test_exclusions_and_explicit_stores():
    states = [
        origins.State("one", b"\x01\x00\x00\x02"),
        origins.State("two", bytes(4), stored=(1,)),
    ]
    got = origins.gather(bytes(4), states, [(3, 4)])
    assert got.values() == {0: [1, 0], 1: [0, 0]}
    assert got.same().tolist() == [1]
    assert got.with_states([bytes((0, 0, 1, 1))]).free.tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="shorter"):
        origins.gather(bytes(5), states, [])


def test_join_keeps_synthetic_only_writes_out_of_proof():
    original = proof.Facts(accesses={(1, True): frozenset({2})}, executed=frozenset({1}))
    extra = proof.Facts(accesses={(2, True): frozenset({2, 3, 4})}, executed=frozenset({2}))
    run = records.Synthesized(extra, (), (), 1, original, {}, ((4, 5),))
    joined = paths.join(original, run)
    assert paths.unproven(original, run) == {2: frozenset({3})}
    assert joined.accesses[(2, True)] == {2, 4}
    assert joined.executed == {1, 2} and not original.ran(2)
    with pytest.raises(ValueError, match="footprint"):
        proof.joined([original], [bytes(5)])
