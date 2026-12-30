"""Branch witnesses for a port-selected memory map.

Only mapped RAM loads untouched by init, play, and instruction fetches can
supply a changed byte. The branch solver proposes changes. A mapped execution
from a certified entry decides whether a proposal reaches the requested side.
It may load the devices the certified calls load.
"""

from collections import defaultdict
from dataclasses import replace
from functools import cache

import numpy as np
from deity_informant_analysis import frontier
from deity_informant_6502.isa import OPCODES
from tqdm import tqdm

from deity_informant_evidence import banked, bankpredicate, facts
from deity_informant_evidence.native import mpu_of
from deity_informant_evidence.synthdomain import memory
from deity_informant_evidence.synthexplain import Evidence, Explanation
from deity_informant_evidence.synthresult import Run, Side, Synthesized, closed_why


def _inputs(states, song, machine, volatile):
    reads = defaultdict(set)
    blocked = {0, 1, *range(0x100, 0x200), *song.fetches}
    for state in states:
        blocked.update(getattr(state, "stored", ()) or ())
    for (pc, store, bank), at in song.bank_accesses.items():
        if store:
            blocked.update(a for a in at if (bank, a) not in song.outputs)
        else:
            reads[pc].update(a for a in at if banked.below(machine, volatile, bank, a))
    first = memory(states[0])
    for state in states[1:]:
        diff = np.frombuffer(first, np.uint8) != np.frombuffer(memory(state), np.uint8)
        blocked.update(np.flatnonzero(diff).tolist())
    variable = set().union(*reads.values()) - blocked
    # A pointer load reads the vector before it reads its indexed data byte.
    indexed = defaultdict(set)
    for pc, store, bank, _, addr in song.bank_bases or ():
        if not store and banked.below(machine, volatile, bank, addr):
            indexed[pc].add(addr)
    return {pc: indexed.get(pc, at) & variable for pc, at in reads.items()}, variable


def _edits(need, roots, reads, variable, image):
    root = roots[0]
    if root.kind == "cell":
        at = {root.at} & variable
    elif root.kind == "load":
        at = reads.get(root.pc, ())
    else:
        return
    if need.relation is None:
        cubes = need.cubes
    elif all(r.kind == "cell" for r in roots[1:]):
        cubes = need.relation[tuple(image[r.at] for r in roots[1:])]
    else:
        return
    for a in sorted(at):
        for mask, value in cubes or ():
            new = (image[a] & ~mask) | value
            if new != image[a]:
                yield ((a, int(mask), int(new)),)


def _proposals(need, reads, variable, image, guards):
    roots = [r for r in need.roots if "value" in r.uses]
    if not roots:
        yield (), "condition has no value roots"
        return
    seen = set()
    for edits in _edits(need, roots, reads, variable, image):
        seen.add(edits)
        yield edits, ""
    if need.relation is not None:
        edits, reason = bankpredicate.joint(need, (), reads, variable, image)
        if edits not in seen and (edits or not guards):
            seen.add(edits)
            yield edits, reason
    if guards:
        edits, reason = bankpredicate.joint(need, guards, reads, variable, image)
        if edits not in seen and (edits or not seen):
            yield edits, reason
    elif not seen:
        yield (), "no satisfying edit of the mapped RAM input"


def _check(got, edits, machine, volatile):
    changed = {a for a, _, _ in edits}
    consumed = set()
    if changed.intersection(got.fetches):
        return "changed RAM used as code"
    for (q, store, bank), at in got.bank_accesses.items():
        for a in changed.intersection(at):
            if store and (bank, a) not in got.outputs:
                return f"changed RAM written by ${q:04X} in bank {bank}"
            if not store and banked.below(machine, volatile, bank, a):
                consumed.add(a)
    if consumed != changed:
        return "changed RAM not read in this mapping"
    return ""


def _find(
    sources, need, guards, reads, variable, machine, volatile, pc, verify, round_, inputs, refused
):
    """``(run, attempts, why)`` of the first proposal whose call takes the side of ``need``;
    ``refused`` ``{(source, edits, side): why}`` those of the rounds before that did not."""
    attempts, side = 0, (need.branch, need.target)
    last = "no mutable RAM root with a satisfying value"
    for n, (label, image) in enumerate(sources):
        for edits, reason in _proposals(need, reads, variable, image, guards):
            if not edits:
                if not attempts:
                    last = reason
                continue
            attempts += 1
            key = n, edits, side
            if key in refused:
                last = refused[key]
                continue
            changed = bytearray(image)
            for a, _, value in edits:
                changed[a] = value
            try:
                got = banked.part(changed, pc, list(volatile), machine, 1, 1, inputs, side)
            except facts.Unproven as exc:
                last = refused[key] = str(exc)
                continue
            if got is None:
                last = refused[key] = "mapped call did not take the side"
                continue
            last = _check(got, edits, machine, volatile)
            if last:
                refused[key] = last
                continue
            cpu = mpu_of()
            run = Run(
                side,
                label,
                0,
                (cpu.x, cpu.y, cpu.p),
                edits,
                bytes(changed),
                got,
                round_,
                ("song data",) * len(edits),
            )
            if verify is not None:
                verify(run)
            return run, attempts, closed_why(run)
    return None, attempts, last


def _all(runs):
    if not runs:
        return facts.Facts(
            banks={},
            bank_accesses={},
            bank_fetches={},
            fetches={},
            bank_values={},
            bank_bases={},
            bank_jumps={},
        )
    return facts.joined(r.facts for r in runs)


def _guards(image, both, dynamic):
    @cache
    def earlier(q, t):
        return frontier.need(image, both.executed, both.edges, (q, t), fetches=dynamic, rows=True)

    def guards(need):
        covered = {k[0] for k in need.conditions}
        return [
            earlier(q, t)
            for q, t in zip(need.path, need.path[1:])
            if q not in covered and OPCODES[image[q]][1] == "rel"
        ]

    return guards


def solve(states, pc, volatile, song, machine, verify, quiet):
    """Find mapped witnesses from the initialized entries and previously closed sides."""
    if song.banks is None or song.fetches is None:
        raise ValueError("synthesis needs a mapped certificate")
    sources = [(getattr(s, "label", i), memory(s)) for i, s in enumerate(states)]
    for (_, image), rec in zip(sources, song.certificates, strict=True):
        if banked.identity(image, pc, machine, volatile) != rec.get("start"):
            raise ValueError("start state or memory map differs from the certificate")
    reads, variable = _inputs(states, song, machine, volatile)
    inputs = banked.loaded(song, machine, volatile)
    editable = np.zeros(65536, bool)
    editable[sorted(variable)] = True
    runs, done, records, refused = [], {}, {}, {}
    rounds = 0
    while True:
        total = _all(runs)
        both = banked.join(song, total)
        image = bytearray(sources[0][1])
        dynamic = {}
        for a, vs in both.fetches.items():
            if len(vs) == 1:
                image[a] = next(iter(vs))
            else:
                dynamic[a] = vs
        sides = frontier.frontier(image, both.executed, both.edges, dynamic)
        guards_for = _guards(image, both, dynamic)
        more = []
        rounds += 1
        for side in tqdm(sides, desc="banked sides", unit="side", disable=quiet):
            key = side[:2]
            need = frontier.need(image, both.executed, both.edges, side, fetches=dynamic, rows=True)
            guards = guards_for(need)
            found, attempts, why = _find(
                sources,
                need,
                guards,
                reads,
                variable,
                machine,
                volatile,
                pc,
                verify,
                rounds,
                inputs,
                refused,
            )
            outcome = "closed" if found else "open"
            if found:
                more.append(found)
            tried = {"mapped": attempts}
            done[key] = Side(*key, outcome, why, tried, {})
            records[key] = Explanation(
                key,
                outcome,
                outcome,
                why,
                path=need.path,
                roots=tuple(
                    dict.fromkeys(
                        (r.kind, r.at, r.pc, tuple(sorted(r.uses)))
                        for n in (*guards, need)
                        for r in n.roots
                    )
                ),
                conditions=tuple(dict.fromkeys(c for n in (*guards, need) for c in n.conditions)),
                tried=tried,
            )
        if not more:
            break
        for run in more:
            sources.append((("synthetic", len(runs)), run.state))
            runs.append(run)
    proof, blocker = (
        bankpredicate.unreachable(image, pc, both, sources, variable, machine)
        if any(s.outcome == "open" for s in done.values())
        else ({}, "")
    )
    for key, side in done.items():
        if side.outcome != "closed" and key in total.edges:
            why = "taken by another mapped witness"
            done[key] = side._replace(outcome="closed", why=why)
            records[key] = records[key]._replace(outcome="closed", kind="closed", why=why)
        elif side.outcome == "open" and key in proof:
            why = proof[key]
            done[key] = side._replace(outcome="unreachable", why=why)
            records[key] = records[key]._replace(
                outcome="unreachable",
                kind="unreachable",
                why=why,
                decides="flag ranges over immutable code from the play entry",
            )
        elif side.outcome == "open":
            why = f"{side.why} (unresolved range proof, {blocker})"
            done[key] = side._replace(why=why)
            records[key] = records[key]._replace(why=why)
    evidence = Evidence(bytes(image), pc, {}, {}, editable.tobytes(), records)
    return Synthesized(
        replace(total, states=()),
        tuple(done[k] for k in sorted(done)),
        tuple(runs),
        rounds,
        song,
        {},
        tuple(volatile),
        evidence,
    )
