import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_probe_motion import direction


@unittest.skipIf(torch is None, "requires torch")
class Direction(unittest.TestCase):
    def test_opposite_and_zero(self):
        before = np.tile([1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0], (8, 1))
        truth = np.tile([False, True, True, True, True, False, False, True], (8, 1))
        after = before + np.array([-0.2, 0.5, 0.1, 0.0, -0.5, 0.4, 0.1, -0.1])
        slots = np.arange(32).reshape(4, 8).T.repeat(2, axis=1)
        item = direction(before, after, truth, slots, 39, [34] * 8)
        self.assertEqual(item["hits"], 40)
        self.assertEqual(item["reparable"], 24)
        self.assertEqual(item["noDistance"], 8)
        self.assertEqual(item["maxFraction"], 0.5)
        self.assertAlmostEqual(item["medianFraction"], 0.35)
        self.assertFalse(item["feasible"])

    def test_tie_on_all_omissions(self):
        a = np.zeros((8, 8))
        slots = np.arange(32).reshape(8, 4).repeat(2, axis=1)
        item = direction(a, a, np.zeros_like(a, dtype=bool), slots, 63, [56] * 8)
        self.assertEqual(item["hits"], 64)
        self.assertEqual(item["reparable"], 0)
        self.assertIsNone(item["maxFraction"])
        self.assertFalse(item["feasible"])
