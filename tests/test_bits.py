"""The bits an address, a control transfer or such a bit depends on."""

import numpy as np

from deity_informant_evidence import compose as K

PLAY = 0x1000


def test_bit_masks_follow_dependences_to_a_fixed_point():
    site = (PLAY << 2 | 0) << 26 | 0x10 << 8 | 0x01
    rows = 0x02 << 0  # bit 0 of $10 depends on bit 1 of $11
    got = {
        "bit_sites": np.array([site], np.uint64).tobytes(),
        "bit_deps": np.array([0x10 << 32 | 0x11], np.uint64).tobytes(),
        "bit_rows": np.array([rows], np.uint64).tobytes(),
    }
    masks, entry = K.needs([[got]])
    assert masks == {0x10: 0x01, 0x11: 0x02} and entry == [masks]
