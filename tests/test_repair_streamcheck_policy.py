import unittest

import numpy as np
import rtm_repair_streamcheck_policy as p


class Verification(unittest.TestCase):
    def test_any_orientation(self):
        data = p.io.load(p.prev.DEST, p.PINS[7081])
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
        d = p.io.load(p.prev.DEST, p.PINS[7081])
        reference = p.observe(d)
        d["index"][:, 2] ^= 1
        d["example"][:] = "hidden"
        d["outputs"][:, 1] = "hidden"
        changed = p.observe(d)
        for key in reference:
            np.testing.assert_array_equal(reference[key], changed[key])

    def test_no_lookahead(self):
        groups = np.tile(np.arange(8), 32)
        self.assertTrue((p.positions(groups) == np.repeat(np.arange(32), 8)).all())
        changed = groups.copy()
        changed[16:] = changed[16:][::-1]
        np.testing.assert_array_equal(
            p.positions(groups)[:16], p.positions(changed)[:16]
        )
        with self.assertRaises(ValueError):
            p.positions(groups[:254])
        with self.assertRaises(ValueError):
            p.positions(groups * 0)
