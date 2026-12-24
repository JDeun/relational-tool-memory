"""Local toy examples only. No checkpoints or language data are loaded."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tailmerge as t


@unittest.skipIf(torch is None, "requires torch")
class TailMerge(unittest.TestCase):
    def test_both_directions_at_midpoint(self):
        self.assertEqual(t.decisions([(32, -4)], 1).tolist(), [[1, 0, 1, 0]])
        self.assertEqual(t.decisions([(32, 4)], -1).tolist(), [[0, 1, 0, 0]])

    def test_zero_and_capped(self):
        self.assertEqual(
            t.decisions([(0, 0), (51, 0), (52, 0)], 1).tolist(),
            [[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]],
        )
        self.assertEqual(
            t.decisions([(128, 1), (128, -1)], 0).tolist(), [[1, 1, 1, 1], [0, 0, 0, 1]]
        )
        for k in (True, 2, 1.0):
            with self.assertRaises(ValueError):
                t.decisions([(1, 0)], k)
