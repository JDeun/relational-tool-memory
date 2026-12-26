import unittest

import numpy as np
import rtm_repair_memodaystopflip_data as d
from rtm_repair_memodaystopflip_score import gates, score


class RecoveryTest(unittest.TestCase):
    def test_channel(self):
        with d.channel() as events:
            self.assertIsNone(next(events))
            with self.assertRaises(ValueError):
                events.send(np.ones((2, 4, 64, 8), bool))

    def test_boundaries(self):
        reg = np.tile(np.repeat([3, 0, 1, 2], 32), (64, 1))
        hidden = {"regime": reg, "source": np.ones((64, 128, 8), int)}
        choices = np.zeros((2, 4, 64, 128, 8), int)
        choices[:, 3, :, 32:40] = 1
        choices[:, 3, :, 64:72] = 1
        r = score({"choice": choices}, hidden)
        self.assertTrue(r["passed"])
        np.testing.assert_array_equal(r["early"][:, 3], 4096)
        np.testing.assert_array_equal(r["late"], 0)
        np.testing.assert_array_equal(r["delta"][:, 1], 1.0)
        np.testing.assert_array_equal(r["delta"][:, 0], 0.125)
        r["delta"][1, 0, 0] = -0.006
        self.assertFalse(gates(r["delta"], r["ci"]))
