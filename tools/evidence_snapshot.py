"""Capture deterministic execution evidence from a single provider process."""

import argparse
import dataclasses
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from tqdm import tqdm


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _freeze(value):
    """Preserve tuple keys, missing fields and sequence order. Exclude elapsed times."""
    if dataclasses.is_dataclass(value):
        value = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, tuple) and hasattr(value, "_asdict"):
        value = {k: v for k, v in value._asdict().items() if k != "time"}
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _freeze(v) for k, v in value.items()}
        return {"rows": sorted(([_freeze(k), _freeze(v)] for k, v in value.items()), key=_json)}
    if isinstance(value, (set, frozenset)):
        return {"set": sorted(map(_freeze, value), key=_json)}
    if isinstance(value, (list, tuple)):
        return list(map(_freeze, value))
    if isinstance(value, bytes):
        return {"sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def bank_image(code):
    """Mutable memory image with the port set to bank seven and code at $0800."""
    ram = bytearray(65536)
    ram[:2] = [7, 7]
    program = bytes.fromhex(code)
    ram[0x800 : 0x800 + len(program)] = program
    return ram


def capture(package, *, workers=1):
    """Exercise flat, prefix, mapped, synthetic and refused runs."""
    trace, banked, runfacts, synth = (
        import_module(f"{package}.{name}") for name in ("trace", "banked", "runfacts", "synth")
    )
    pc, volatile = 0x800, ((0xC000, 0xC001),)
    image = bytes(bank_image("a5 20 29 80 f0 06 8d 01 c0 8d 00 c0 60"))
    mapped = bytes(bank_image("ad 00 a0 aa bd 00 20 a5 01 49 01 85 01 60"))
    machine = banked.Map({(7, 0xA000): bytes([5])})
    proof = runfacts.certify([image], pc, volatile)
    synthetic = synth.synth([image], pc, volatile, proof, quiet=True)
    data = {
        "version": 1,
        "entry": pc,
        "volatile": volatile,
        "images": (image, mapped),
        "rom": machine.roms,
        "observation": trace.collect(image, lambda session: session.call(pc), ea=True).to_dict(),
        "repeated": proof,
        "prefix": runfacts.certify(
            [mapped, image, image], pc, volatile, calls=[1, 2, 3], workers=workers
        ),
        "banked": runfacts.certify([mapped], pc, (), machine=machine),
        "synthetic": synthetic,
        "paths": synth.join(proof, synthetic),
        "excluded": synth.unproven(proof, synthetic),
    }
    try:
        runfacts.certify([mapped], pc, (), machine=machine, limit=1)
    except runfacts.Unproven as exc:
        data["refusal"] = [type(exc).__name__, str(exc)]
    else:
        raise AssertionError("expected the mapped prefix to remain open")
    return _json(_freeze(data)).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--module", default="deity_informant_evidence")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    for module in tqdm([args.module], unit="provider"):
        data = capture(module, workers=args.workers)
        args.output.write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), args.output)


if __name__ == "__main__":
    main()
