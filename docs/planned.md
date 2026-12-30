# Planning a proof

`planned.certify` observes calls and builds a model of the state
carried between them. A repeat of the complete state can close the proof
directly. Otherwise the planner can use the dependencies of observed
segments and the bits needed by their transitions. It condenses dependency
cycles and visits the resulting units in dependency order.

The certificate records the selected strategy, checked prefix and
closure information. Predictions guide the search. Only a completed
check establishes [exactness](facts.md#exactness). `workers` controls
concurrency across distinct initial states. Use `timings` separately
from evidence when profiling.

## Fuzzing

`python tools/fuzz_facts.py --help` lists the random program shapes,
call counts, seeds and proof modes. The check compares events of
played calls with certified facts. A timed-out seed is inconclusive.
