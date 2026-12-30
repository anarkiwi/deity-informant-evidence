# Native runs

`native.mpu_of` accepts an existing processor, native memory or an initial
image. The wrapper transfers the processor's register and mapping state
to the execution provider, runs over the same RAM and restores the state
left by the run. Python memory hooks still receive their events.

`MPU.orbit` returns the stop reason, distinct state count, ordered set of
access keys and ordered set of transfer keys. Decode the keys with
`layout.access_fields` and `layout.edges_of`. Only the closed result
establishes a detected repeat. `native.Cancel` provides a cancellation
scope shared across entered threads.
