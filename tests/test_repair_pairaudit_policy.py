import unittest

import numpy as np
import rtm_repair_pairaudit_policy as p


class Verification(unittest.TestCase):
    def test_any_orientation(self):
        data = p.io.load(p.prev.DEST, p.PINS[7072])
        raw = p.observe(data)
        self.assertEqual(raw["recorded"].shape, (8, 4, 2))
        np.testing.assert_array_equal(
            raw["observed"][:, :, 0], np.broadcast_to(p.SIGNS, (8, 4, 2))
        )
        np.testing.assert_array_equal(
            raw["observed"][:, :, 1], -raw["observed"][:, :, 0]
        )
        np.testing.assert_array_equal(raw["liveChoice"][0], 1 - 2 * data["index"][:, 2])
        np.testing.assert_array_equal(raw["liveChoice"][0], -raw["liveChoice"][1])

    def test_mapping_does_not_leak(self):
        d = p.io.load(p.prev.DEST, p.PINS[7072])
        reference = p.observe(d)
        d["index"][:, 2] ^= 1
        d["example"][:] = "hidden"
        d["outputs"][:, 1] = "hidden"
        changed = p.observe(d)
        for key in reference:
            np.testing.assert_array_equal(reference[key], changed[key])

    def test_repair(self):
        self.assertEqual(p.recover(-1, (-1, 1)), [-1, 1, -1])
        self.assertEqual(p.mixed(1, -1, 1), [1, 1, -1])
        self.assertEqual(p.mixed(-1, 1, 0), [-1, -1, 1])
