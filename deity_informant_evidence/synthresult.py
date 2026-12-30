"""What a synthesis gives, whatever memory it runs over: how each frontier side ends, the
accepted runs, and the result that holds them (docs/synth.md)."""

from deity_informant_evidence.layout import TAINT_REGS
from deity_informant_evidence.native import REG
from deity_informant_evidence.core.records import OUTCOMES, Run, Side, Synthesized

__all__ = ["OUTCOMES", "Run", "Side", "Synthesized", "closed_why"]


def closed_why(run):
    """The ``why`` of the side accepted ``run`` closes: the call it changes, the changes, and the
    stores and loads admitted past the song set's."""
    changed = ", ".join(
        f"${loc:04X}&{m:02X}={v:02X}" if loc < REG else f"{TAINT_REGS[loc][0]}&{m:02X}={v:02X}"
        for loc, m, v in run.changed
    )
    admitted = ", ".join(f"${q:04X} to ${a:04X}" for q, a in run.admitted)
    over = ", ".join(f"${a:04X} at ${q:04X} through ${b:04X}" for q, b, a in run.overreads)
    return (
        f"{run.source}#{run.call}: {changed}"
        + (f"; admits {admitted}" if admitted else "")
        + (f"; reads past the song set {over}" if over else "")
    )
