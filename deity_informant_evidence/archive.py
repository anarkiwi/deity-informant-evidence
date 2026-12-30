"""Migration reader for trusted evidence pickles. Never use on untrusted input."""

import pickle

from .core import observation, origins, proof, records

_CLASSES = {
    ("facts", "Facts"): proof.Facts,
    ("trace", "Facts"): observation.Facts,
    ("provenance", "State"): origins.State,
    ("provenance", "Starts"): origins.Starts,
    ("synthresult", "Side"): records.Side,
    ("synthresult", "Run"): records.Run,
    ("synthresult", "Synthesized"): records.Synthesized,
    ("synthexplain", "Evidence"): records.Evidence,
}
_CPU = {
    ("banked", "Map"),
    ("banked", "Measurement"),
    ("provenance", "Init"),
    ("synthexplain", "Explanation"),
    ("coverage._core", "CoverageMap"),
}


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        namespace, _, path = module.partition(".")
        if namespace == "awhbitahl":
            key = path, name
            if key in _CLASSES:
                return _CLASSES[key]
            if key not in _CPU:
                raise pickle.UnpicklingError(f"unsupported evidence class {module}.{name}")
            module = f"{__package__}.{path}"
        return super().find_class(module, name)


def load_trusted(stream):
    """Load an evidence pickle from a trusted binary file. Pickles can execute code."""
    return _Reader(stream).load()
