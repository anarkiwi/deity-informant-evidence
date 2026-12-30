# Coverage data

Install the [coverage extra](api.md#coverage). `CoverageMPU` and
`CoverageVM` update a `CoverageMap` with address flags, counts,
branches, transfers and code variants. Merge maps from compatible
programs with `merge`. `save` and `load` preserve the arrays and
relations.

Source sidecars use the `.jcov` suffix and contain line addresses,
static arcs, transitions and optional obligations. Generate them with
`coverage.elf.write_sidecars`. When using pytest, register the plugin
explicitly and combine the per-worker data files with coverage.py.
