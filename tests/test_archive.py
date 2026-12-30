"""Migration of serialized facts without the original package."""

import io
import pickle

import pytest

from deity_informant_evidence.archive import load_trusted
from deity_informant_evidence.core import observation, origins, proof, records


@pytest.mark.parametrize(
    "record, module",
    [
        (proof.Facts(executed=frozenset({1})), "facts"),
        (observation.Facts(starts=[2]), "trace"),
        (origins.State("one", b"abc"), "provenance"),
        (records.Synthesized(proof.Facts(), (), (), 0, proof.Facts(), {}), "synthresult"),
    ],
)
def test_migrated_pickle(record, module):
    current = pickle.dumps(record, protocol=3)
    archived = current.replace(
        type(record).__module__.encode(), f"awhbitahl.{module}".encode()
    ).replace(proof.__name__.encode(), b"awhbitahl.facts")
    assert archived != current
    assert load_trusted(io.BytesIO(archived)) == record


def test_unknown_archived_class():
    with pytest.raises(pickle.UnpicklingError, match="unsupported evidence class"):
        load_trusted(io.BytesIO(b"cawhbitahl.unknown\nFacts\n."))
