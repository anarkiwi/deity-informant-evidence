"""Compare source- and worker-independent evidence with an external reference."""

import json
from pathlib import Path

import pytest

from evidence_snapshot import capture


@pytest.mark.parametrize("workers", [1, 2])
def test_reference(workers):
    expected = Path(__file__).with_name("reference.json").read_bytes()
    got = capture("deity_informant_evidence", workers=workers)
    assert json.loads(got) == json.loads(expected)
