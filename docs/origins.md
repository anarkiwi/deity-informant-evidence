# Source provenance

The Apache-2.0 source is [awhbitahl at a463ff96](https://github.com/anarkiwi/awhbitahl/tree/a463ff9620d947e5aee05ba4c0f0d7573a88e2ca).
Python modules under `deity_informant_evidence/` correspond to
`awhbitahl/` at the same relative path, including `coverage/`, with the
following extractions.

| Destination | Source under awhbitahl/ |
| --- | --- |
| core/observation.py | trace.py, observed facts |
| core/origins.py | provenance.py, state records and gathering |
| core/proof.py | facts.py, fact records, queries, exactness, unions and comparisons |
| core/banks.py | banked.py, grouped rows, omissions and joins |
| core/paths.py | synth.py, frontier and path joins |
| core/records.py | synthresult.py and synthexplain.py, synthetic records |
| core/__init__.py | New scope and batch interfaces over deity-informant-ir |

The tests and `tools/fuzz_facts.py` derive from like-named files at that
revision. The core tests are new. The ELF tests build a short branch fixture
from Jennings-assembled instructions in a DWARF object. No external executable
or music fixtures are distributed. The execution provider supplies the native
drivers. Static facts, graphs, value sets and frontier analysis come from
deity-informant-analysis.

## Reference data

`tests/reference.json` is the canonical output of
`python tools/evidence_snapshot.py tests/reference.json --module awhbitahl`
in a separate reference environment with awhbitahl 0.20.1, cloudchaymber
0.24.0 and Jennings 0.58.0. The two byte programs are defined in the
snapshot tool. One tests an unvisited conditional store, and one switches
between RAM and mapped ROM. The comparison includes finite call counts,
closure, a refused limit, a repeated initial state, paths and their
omitted stores. Elapsed times are excluded. The current provider is
exercised with one and two workers and requires no reference packages.
