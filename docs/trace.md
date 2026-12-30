# Observations

`trace.collect` gives a fresh session to the driver on each of two
passes. Keep calls and device inputs reproducible across passes. The
first establishes starts and control transfers. The second gathers
writes and page-one activity. Pass `ea=True` for strided effective address
records. Use `Facts.dumps` and `Facts.loads` for observation JSON.

## Free runs

A free-running host can provide banked edges, fetches, data accesses,
interrupt entries, beam positions and nested drive observations.
`for_bank` projects the starts and outgoing edges for one mapping.

## Copies

Copy runs contain destination, source, length and an under-I/O flag.
`copies.pairs` expands them and `copies.runs` coalesces only contiguous
pairs with the same flag. Keep `copies_dropped` with the observations.
