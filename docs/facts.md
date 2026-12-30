# Repeated-call facts

## One facts type

`facts.Facts` records runs from initial images in the caller's order.
`accesses[(pc, store)]` lists data addresses. `slots[(pc, store, i)]`
partitions those addresses by access ordinal. `bases` uses the same key
for pairs of base and index. Pointer bytes precede the final data access.
A missing map means the proof did not establish that relation. An empty
map and a map containing address zero have distinct meanings.

`facts.joined` concatenates per-state maps by default. `facts.union`
merges matching state positions. Both drop slot placement for an
instruction if a contributing proof leaves it open. Image-aware joins
include the initial value of a byte that a state leaves untouched.
`facts.footprint` returns three masks for loads, stores and instruction
bytes including wrapped operands and observed instruction variants.

## Entry registers

`runfacts.certify` assumes calls with A set to zero. The certificate
records the assumptions of the producer. `runfacts.certify_entry` accepts
an explicit assumption list, and drops value fields for an unbounded
proof unless the caller requests them. The `entry` module provides
`stub` and `entered` for entering a routine with supplied registers.

## Length mode

Supply a finite `calls` count to restrict the claim to those calls.
A sequence gives the horizon of each state separately. A `None` item
requires a closure proof for that state. Equivalent state and count pairs
share computation while retaining every position in the result.

## Forever mode

Without a call count the producer must establish a repeat or another
supported closure. The search limit only bounds the work. Exhausting the
limit without a certificate raises `Unproven`. See [planning](planned.md).

## Inputs

The CPU adapter receives half-open volatile ranges. An input range allows
a load to return an arbitrary byte. A volatile load with no supporting
proof can raise `Reads`, a subclass of `Unproven`. Do not combine the flat
input argument with a mapped machine.

## Answers

The answers producer checks the effect of alternate device responses.
The certificate must account for paths made possible by the answers.
A single observed answer cannot establish that a different answer is
impossible.

## Records

Inspect `certificates` together with `assumed` and `proven`. The scope
of a finite certificate is part of its claim. Per-state fields preserve
the contribution of each initial state. `factsdiff` compares elements,
while [source records](factsources.md) explain their origins.

## Exactness

`exactness` records the check method, prefix call count and any additional
checks. Supported methods are in `facts.EXACT_BY`. Only use a successful
certificate with its matching state order, host, memory map and call policy.
For scoped interchange see [the IR interface](api.md#core).
