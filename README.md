# Deity Informant Evidence

Collect execution observations, certify repeated calls and join synthetic paths for lifting.
Linux and Python 3.12 or newer are required.

```sh
pip install deity-informant-evidence
pip install 'deity-informant-evidence[cpu]'
pip install 'deity-informant-evidence[coverage]'
```

The base install provides scoped IR evidence and the [proof algebra](docs/api.md).
The CPU extra adds 6502 execution, certification and path synthesis. The coverage
extra includes CPU support, ELF source reporting and an opt-in pytest plugin.

```python
from deity_informant_evidence import runfacts

image = bytearray(65536)
image[0x1000] = 0x60  # RTS
proof = runfacts.certify([bytes(image)], 0x1000, (), calls=1)
assert proof.ran(0x1000)
```

See [usage and testing](docs/api.md) and [source attribution](docs/origins.md).
