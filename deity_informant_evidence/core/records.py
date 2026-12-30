"""Synthetic execution records and frontier outcomes."""

from typing import NamedTuple

from .proof import Facts


class Evidence(NamedTuple):
    """What :func:`explain` reads of a synth beside its sides: the image, the entry, the
    stored bits ``held``, the init-only values, the song data mask's bytes, and each side
    not closed's :class:`Explanation` (``records``)."""

    image: bytes
    pc: int
    held: dict
    init: dict
    song: bytes
    records: dict


#: The ways a frontier side ends.
OUTCOMES = ("closed", "unreachable", "unread", "open")


class Side(NamedTuple):
    """A frontier side and how it ends: ``outcome`` one of :data:`OUTCOMES`, ``why`` its
    reason, ``tried`` the counts of what was tried, ``time`` its seconds per phase and
    ``spent`` the bounds of the search that left a candidate of it untried
    (docs/synth.md, *Bounds*)."""

    branch: int
    target: int
    outcome: str
    why: str
    tried: dict
    time: dict
    spent: tuple = ()


class Run(NamedTuple):
    """An accepted run taking ``side`` from the entry of call class ``call`` of start state
    ``source`` (a song state's label or ``("synthetic", k)``), registers ``regs`` ``(x, y,
    p)``, ``changed`` ``((loc, mask, value), ...)``; ``state`` the image certified from;
    ``facts`` the :class:`~deity_informant_evidence.facts.Facts` of its certified call, ``round``
    the round
    of synth's rounds that accepted it, ``kinds`` the domain's kind
    (:meth:`~deity_informant_evidence.synthdomain.Domain.kind`) of each ``changed`` location then,
    and
    ``admitted`` its stores ``(pc, address)`` at code no certified call runs,
    ``overreads`` its loads ``(pc, base, address)`` past the song set's reads at their bases."""

    side: tuple
    source: object
    call: int
    regs: tuple
    changed: tuple
    state: bytes
    facts: object = None
    round: int = 0
    kinds: tuple = ()
    admitted: tuple = ()
    overreads: tuple = ()


class Synthesized(NamedTuple):
    """:func:`deity_informant_evidence.synth.synth`'s result: ``facts`` what the accepted states'
    certified
    calls give, ``sides`` a :class:`Side` per frontier side, ``runs`` the accepted :class:`Run`,
    ``rounds`` the frontiers tried, ``song`` the song set's facts, ``time`` the seconds
    spent per phase (:data:`deity_informant_evidence.synth.PHASES`), ``volatile`` the ranges synth
    took as
    volatile and ``evidence`` what :func:`deity_informant_evidence.synth.explain` reads
    (:class:`~deity_informant_evidence.synthexplain.Evidence`)."""

    facts: Facts
    sides: tuple
    runs: tuple
    rounds: int
    song: Facts
    time: dict
    volatile: tuple = ()
    evidence: Evidence = None

    def provenance(self, kind, element):
        """``"song"`` where the song facts hold ``element`` of ``kind``, ``"synthetic"``
        where only the synthetic ones do, else None. ``executed`` and ``edges`` take the
        item; ``accesses``, ``slots`` and ``bases`` take ``(key, item)``."""
        for name, facts in (("song", self.song), ("synthetic", self.facts)):
            if kind in ("executed", "edges"):
                if element in getattr(facts, kind):
                    return name
            elif element[1] in getattr(facts, kind).get(element[0], ()):
                return name
        return None
