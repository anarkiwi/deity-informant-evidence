# Synthetic execution

`synth.synth` starts from certified calls and explores the untaken sides
of the frontier. Candidate runs keep the source state and call number,
entry registers, changed locations, masks and values. The result records
each side's outcome, search bounds and reasons. Interpret `closed` as
a witnessed side, `unreachable` as a ruled-out side, and both `unread`
and `open` as unresolved.

## The join

`synth.join` returns paths for lifting. The original certificate continues
to describe playback. A synthetic write to a location outside the
certified stores and volatile outputs is excluded from accesses, slots
and bases. Mapped runs qualify stores by bank. Inspect `synth.unproven`
or `banked.omitted` for the corresponding exclusions. The internal
frontier may retain additional writes while exploring successors.
