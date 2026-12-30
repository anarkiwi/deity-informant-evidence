# Devices

`native.machine_of` converts the device list, periods and entry of a
Jennings machine for the native drivers. Relevant device state
participates in orbit identity. Use the same mapping and initial device
state for a proof and its replay.

`banked.Map` describes port-selected ROM and I/O windows by effective
bank and start address. Its bank-qualified access maps distinguish the
same CPU address backed by different storage.
