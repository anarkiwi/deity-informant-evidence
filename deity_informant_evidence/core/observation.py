"""Observed executions and their union, projection and serialization."""

import json
from collections import defaultdict
from dataclasses import dataclass, field
from deity_informant_evidence import copies as _copies


@dataclass
class Facts:
    """Executed ``starts``, ``(pc, next)`` transfer ``edges``, stored values ``writes``, the
    ``page1`` instructions whose accesses reached $0100-$01FF with the ``[lo, hi]`` page-1
    addresses each reached, the stack
    ``heights`` each start was seen at (relative to its call's entry, pushes negative), and
    the ``entry_sp`` values (SP after the call's return address) each entry was called at; on a
    banked host, the bank configuration indices ``banks`` each start ran in (CPU port bits
    0–2, asserted EXROM and GAME in bits 3 and 4, cartridge RAM in bit 5, cartridge
    present in bit 6, bank number from bit 7), the ROML/ROMH addresses ``cart_reads``
    read by each ``(pc, cartridge bank)``, and the
    ``entry_port`` ``[dir, data]`` port register values each entry was called with; with
    ``collect(..., ea=True)`` the effective-address evidence ``ea`` (:meth:`EA.records`); from
    a free-running machine (docs/trace.md, *Free runs*) the opcodes ``fetches`` per start, data
    ``accesses`` per ``(pc, store)``, the interrupt ``entries`` ``{pc: kind}``, the
    ``entry_beams`` ``[line, line cycle]`` each handler was entered at, the ``io_beams``
    each I/O access ``(pc, addr, "read" | "write")`` was made at, the ``drives``
    ``{unit: Facts}`` of each attached drive's CPU, in its own address space, and the
    ``copies`` runs ``[dst, src, length, under_io]`` with the ``copies_dropped`` count, also
    by storing ``(pc, mapping)`` in ``copy_pcs`` and, of those loaded from a cartridge, by
    storing PC and the cartridge bank loaded from in ``cart_copies``."""

    starts: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    writes: dict = field(default_factory=dict)
    page1: dict = field(default_factory=dict)
    heights: dict = field(default_factory=dict)
    entry_sp: dict = field(default_factory=dict)
    banks: dict = field(default_factory=dict)
    entry_port: dict = field(default_factory=dict)
    ea: dict = field(default_factory=dict)
    fetches: dict = field(default_factory=dict)
    accesses: dict = field(default_factory=dict)
    entries: dict = field(default_factory=dict)
    entry_beams: dict = field(default_factory=dict)
    io_beams: dict = field(default_factory=dict)
    drives: dict = field(default_factory=dict)
    copies: list = field(default_factory=list)
    copies_dropped: int = 0
    cart_reads: dict = field(default_factory=dict)

    bank_edges: list = field(default_factory=list)
    bank_fetches: dict = field(default_factory=dict)
    bank_accesses: dict = field(default_factory=dict)
    bank_entry_beams: dict = field(default_factory=dict)
    bank_io_beams: dict = field(default_factory=dict)

    copy_pcs: dict = field(default_factory=dict)
    cart_copies: dict = field(default_factory=dict)

    def for_bank(self, mapping):
        """Code facts for one packed mapping, including its outgoing transfers."""
        sites = {k: v for k, v in self.copy_pcs.items() if k[1] == mapping}
        starts = sorted(pc for pc, banks in self.banks.items() if mapping in banks)
        edges = [e for e in self.bank_edges if e[1] == mapping]
        fetches = {k: v for k, v in self.bank_fetches.items() if k[1] == mapping}
        accesses = {k: v for k, v in self.bank_accesses.items() if k[2] == mapping}
        io = {k: v for k, v in self.bank_io_beams.items() if k[-1] == mapping}
        entry = {k: v for k, v in self.bank_entry_beams.items() if k[-1] == mapping}
        return Facts(
            copy_pcs=sites,
            copies=_copies.aggregate(sites),
            starts=starts,
            io_beams={k[:-1]: v for k, v in io.items()},
            entry_beams={p: v for (p, _), v in entry.items()},
            bank_io_beams=io,
            bank_entry_beams=entry,
            banks={pc: [mapping] for pc in starts},
            edges=sorted({(p, q) for p, _, q, _ in edges}),
            fetches={p: v for (p, _), v in fetches.items()},
            accesses={(p, w): v for (p, w, _), v in accesses.items()},
            bank_edges=edges,
            bank_fetches=fetches,
            bank_accesses=accesses,
        )

    def union(self, other):
        """The facts of both runs: every set field merged, ``page1`` ranges widened, ``drives``
        joined per unit, ``copies`` merged per pair and ``copies_dropped`` summed. ``ea`` is not
        merged: it is kept only where one side has none."""
        out = Facts(starts=sorted(set(self.starts) | set(other.starts)))
        out.edges = sorted(set(map(tuple, self.edges)) | set(map(tuple, other.edges)))
        out.bank_edges = sorted(set(self.bank_edges) | set(other.bank_edges))
        for name in (
            "bank_fetches",
            "bank_accesses",
            "writes",
            "heights",
            "entry_sp",
            "banks",
            "fetches",
            "accesses",
            "cart_reads",
        ):
            a, b = getattr(self, name), getattr(other, name)
            setattr(out, name, {k: sorted(set(a.get(k, ())) | set(b.get(k, ()))) for k in a | b})
        ports = defaultdict(set)
        for src in (self.entry_port, other.entry_port):
            for k, vs in src.items():
                ports[k].update(map(tuple, vs))
        out.entry_port = {k: sorted(map(list, v)) for k, v in ports.items()}
        for name in ("entry_beams", "io_beams", "bank_entry_beams", "bank_io_beams"):
            beams = defaultdict(set)
            for src in (getattr(self, name), getattr(other, name)):
                for k, vs in src.items():
                    beams[k].update(map(tuple, vs))
            setattr(out, name, {k: sorted(map(list, v)) for k, v in sorted(beams.items())})
        out.page1 = dict(self.page1)
        for pc, (lo, hi) in other.page1.items():
            old = out.page1.get(pc, (lo, hi))
            out.page1[pc] = [min(old[0], lo), max(old[1], hi)]
        out.entries = {**self.entries, **other.entries}
        out.ea = self.ea or other.ea
        out.drives = dict(self.drives)
        for u, f in other.drives.items():
            out.drives[u] = out.drives[u].union(f) if u in out.drives else f
        for name in ("copy_pcs", "cart_copies"):
            a, b = getattr(self, name), getattr(other, name)
            setattr(out, name, {k: _copies.union(a.get(k, []), b.get(k, [])) for k in a | b})
        out.copies = _copies.union(self.copies, other.copies)
        out.copies_dropped = self.copies_dropped + other.copies_dropped
        return out

    def to_dict(self):
        d = {
            "starts": list(self.starts),
            "edges": [list(e) for e in self.edges],
            "writes": {int(a): sorted(v) for a, v in self.writes.items()},
            "page1": {int(a): list(r) for a, r in self.page1.items()},
            "heights": {int(a): sorted(v) for a, v in self.heights.items()},
            "entry_sp": {int(a): sorted(v) for a, v in self.entry_sp.items()},
            "banks": {int(a): sorted(v) for a, v in self.banks.items()},
            "entry_port": {int(a): sorted(map(list, v)) for a, v in self.entry_port.items()},
        }
        if self.ea:
            d["ea"] = {
                int(pc): {int(op): dict(r) for op, r in v.items()} for pc, v in self.ea.items()
            }
        if self.fetches:
            d["fetches"] = {int(a): sorted(v) for a, v in self.fetches.items()}
        if self.accesses:
            d["accesses"] = [[int(p), bool(st), sorted(v)] for (p, st), v in self.accesses.items()]
        if self.bank_edges:
            d["bank_edges"] = list(map(list, self.bank_edges))
        for name in ("bank_fetches", "bank_accesses", "bank_entry_beams", "bank_io_beams"):
            rows = getattr(self, name)
            if rows:
                d[name] = [[*key, sorted(v)] for key, v in sorted(rows.items())]
        if self.cart_reads:
            d["cart_reads"] = [
                [int(p), int(bank), sorted(v)] for (p, bank), v in sorted(self.cart_reads.items())
            ]
        if self.entries:
            d["entries"] = {int(a): k for a, k in self.entries.items()}
        if self.entry_beams:
            d["entry_beams"] = {int(a): sorted(map(list, v)) for a, v in self.entry_beams.items()}
        if self.io_beams:
            d["io_beams"] = [
                [int(p), int(a), k, sorted(map(list, v))] for (p, a, k), v in self.io_beams.items()
            ]
        if self.drives:
            d["drives"] = {int(u): f.to_dict() for u, f in self.drives.items()}
        for name in ("copy_pcs", "cart_copies"):
            sites = getattr(self, name)
            if sites:
                d[name] = [[pc, bank, rows] for (pc, bank), rows in sorted(sites.items())]
        if self.copies:
            d["copies"] = [[int(a), int(s), int(n), bool(u)] for a, s, n, u in self.copies]
        if self.copies_dropped:
            d["copies_dropped"] = int(self.copies_dropped)
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(
            starts=[int(s) for s in d.get("starts", [])],
            edges=[(int(p), int(q)) for p, q in d.get("edges", [])],
            writes={int(a): sorted(int(x) for x in v) for a, v in d.get("writes", {}).items()},
            page1={int(a): [int(lo), int(hi)] for a, (lo, hi) in d.get("page1", {}).items()},
            heights={int(a): sorted(int(x) for x in v) for a, v in d.get("heights", {}).items()},
            entry_sp={int(a): sorted(int(x) for x in v) for a, v in d.get("entry_sp", {}).items()},
            banks={int(a): sorted(int(x) for x in v) for a, v in d.get("banks", {}).items()},
            entry_port={
                int(a): sorted([int(p), int(q)] for p, q in v)
                for a, v in d.get("entry_port", {}).items()
            },
            ea={
                int(pc): {int(op): dict(r) for op, r in v.items()}
                for pc, v in d.get("ea", {}).items()
            },
            fetches={int(a): sorted(int(x) for x in v) for a, v in d.get("fetches", {}).items()},
            accesses={
                (int(p), bool(st)): sorted(int(x) for x in v) for p, st, v in d.get("accesses", [])
            },
            bank_io_beams={(p, a, k, b): v for p, a, k, b, v in d.get("bank_io_beams", [])},
            bank_entry_beams={(p, b): v for p, b, v in d.get("bank_entry_beams", [])},
            bank_edges=[tuple(e) for e in d.get("bank_edges", [])],
            bank_fetches={(p, b): v for p, b, v in d.get("bank_fetches", [])},
            bank_accesses={(p, w, b): v for p, w, b, v in d.get("bank_accesses", [])},
            cart_reads={
                (int(p), int(bank)): sorted(map(int, v)) for p, bank, v in d.get("cart_reads", [])
            },
            entries={int(a): k for a, k in d.get("entries", {}).items()},
            entry_beams={
                int(a): sorted([int(p), int(q)] for p, q in v)
                for a, v in d.get("entry_beams", {}).items()
            },
            io_beams={
                (int(p), int(a), str(k)): sorted([int(x), int(y)] for x, y in v)
                for p, a, k, v in d.get("io_beams", [])
            },
            drives={int(u): cls.from_dict(f) for u, f in d.get("drives", {}).items()},
            copies=[[int(a), int(s), int(n), bool(u)] for a, s, n, u in d.get("copies", [])],
            copy_pcs={(pc, bank): rows for pc, bank, rows in d.get("copy_pcs", [])},
            cart_copies={(pc, bank): rows for pc, bank, rows in d.get("cart_copies", [])},
            copies_dropped=int(d.get("copies_dropped", 0)),
        )

    def dumps(self):
        return json.dumps(self.to_dict())

    @classmethod
    def loads(cls, s):
        return cls.from_dict(json.loads(s))
