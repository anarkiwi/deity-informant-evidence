# Execution evidence API

## Core

Use `core.observe(snapshot, executor)` for an IR batch. The executor receives
the scope and its states in order. The returned immutable snapshot appends
one observation and preserves event order. Use `deity_informant_ir.encode`
and `decode` to save and validate the four record kinds. A missing event
does not exclude a path.

Use `core.require_certificate(expected, source, record)` on an IR certificate
from a trusted producer before applying it. It checks the version, complete
scope, graph, record type and membership. This check assumes the producer's
claim is authentic. It does not verify the proof algorithm.

The following modules expose the working records used by the execution
adapter. They can be used independently of the processor implementation.

* `core.observation.Facts` holds starts, transfers, writes, fetches and
  device records. Use `union`, `for_bank`, `dumps` and `loads` on observations.
* `core.origins.gather(image, states, exclusions)` combines initial memories,
  preserving labels, I/O order and explicit stores. Ranges are half-open.
* `core.proof.Facts` holds certified facts. `joined` concatenates states and
  `union` combines corresponding states. Image-aware joins require a
  `footprint(facts, image)` callback returning load, store and code masks.
* `core.paths.join` adds witnessed paths for a lift. `unproven` reports
  stores omitted from those paths. Keep the original certificate for playback.
  `factsdiff.compare` and `factsources.Sources` explain changes in elements.

## CPU adapter

Install the `cpu` extra for the following modules. Provide full 64 KiB
initial images. Supply volatile and input ranges as half-open intervals.

* `trace.collect(image, driver, ea=True)` calls the driver twice with a
  session. Use `session.call(pc, a)` to capture effective addresses.
* `provenance.starts` runs initialization. `provenance.gather` combines
  states excluding the stack page and volatile ranges.
* `runfacts.certify(states, pc, volatile, calls=...)` fixes A to zero and
  accepts a count, one count per state or `None` for all calls. Use
  `machine=banked.Map(...)` for mapped memory. `facts.Unproven` and its
  subclass `facts.Reads` report refusal.
* `synth.synth(states, pc, volatile, proof)` explores unvisited sides. Use
  `synth.join(proof, result)` for lifting. Only an unreachable outcome
  rules out a branch. `synth.explain` reports the decision.
* `native.mpu_of` wraps a Jennings processor for native runs.
  `cost.recording` and `costreport` provide work counts. Load only trusted
  pickle files with the diagnostic commands.

## Coverage

Install the `coverage` extra. Enable the pytest fixture explicitly with
`pytest -p deity_informant_evidence.coverage.pytest_plugin --cov6502`.
Use `cov6502.mpu` or `cov6502.adopt`, then `cov6502.sources` to register
sources. Set `plugins = deity_informant_evidence.coverage.plugin` and
`branch = True` under `[run]` in the coverage configuration.
The `coverage.elf` module loads an ELF image and emits source sidecars.

## Development

Install the `dev` extra and GNU binutils. Run
`pytest -n auto --dist=worksteal --cov=deity_informant_evidence`.
`pyproject.toml` lists the modules of each extra under `[tool.boundaries.extras]`.
CI imports every other module from a wheel installed without extras, and
`lint-imports` checks the import order of the modules that make facts.
Run `python tools/fuzz_facts.py --help` for generated-program comparisons.

## Trusted archives

Use `archive.load_trusted(stream)` for trusted binary evidence pickles. It
maps historical fact records to the current classes. Machine-specific
records require the CPU extra. The reader also accepts current pickles.
Pickles can execute arbitrary code. Only open files from trusted producers.
Use the IR codec for exchange.

`di-facts-diff` and `di-facts-sources` accept these same trusted files.
