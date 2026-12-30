# Fact sources

`factsources.Sources` indexes certificate contributions by state
(`sN`) and synthetic contributions by run (`rN`). Use
`di-facts-sources --help` to select individual elements from trusted
archives. A record without the necessary evidence can raise `Unsourced`.

## Tools facts_diff py

`di-facts-diff first.pkl second.pkl --json` lists added and removed
elements and reports changes to side outcomes. Inspect scope, optional
maps and state order separately. Two proofs may have identical element
sets and different premises.
