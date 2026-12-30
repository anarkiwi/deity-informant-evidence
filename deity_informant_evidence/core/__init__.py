"""Scoped records and proof selection over the shared IR."""

from msgspec.structs import replace

import deity_informant_ir as ir


def observe(snapshot: ir.Snapshot, executor: ir.BatchExecution) -> ir.Snapshot:
    """Append an observation from one ordered batch, preserving prior evidence."""
    ir.encode(snapshot)
    scope = snapshot.scope
    record = ir.Observation(tuple(executor.execute(scope, scope.states)))
    result = replace(snapshot, evidence=(*snapshot.evidence, record))
    ir.encode(result)
    return result


def require_certificate(
    expected: ir.Snapshot, source: ir.Snapshot, record: ir.CertifiedFacts
) -> ir.CertifiedFacts:
    """Select a supplied certificate for exactly these assumptions and this graph."""
    expected.require_compatible(source)
    if not isinstance(record, ir.CertifiedFacts) or record not in source.evidence:
        raise ValueError("expected a certified record from the supplied snapshot")
    ir.encode(source)
    return record
