import unittest

import rtm_repair_memodaydory_gansey as g
import torch


class GanseyTest(unittest.TestCase):
    def test_no_read(self):
        gap = torch.ones(2, dtype=torch.double)
        base = torch.zeros(2, 4, dtype=torch.double)
        value, active = g.masked(
            None, None, None, "matrix", base, gap, {"alpha": 1, "limit": 1 / 256}
        )
        self.assertTrue(value.equal(base))
        self.assertFalse(bool(active.any()))

    def test_masked(self):
        freq = torch.tensor(
            [[8.0, 0, 0, 0, 0, 0], [0.0, 8, 0, 0, 0, 0]], dtype=torch.double
        )
        weights = {"residual.nonlinear": torch.zeros(116, dtype=torch.double)}
        weights["residual.nonlinear"][-4:] = 4
        value, active = g.masked(
            None,
            freq,
            weights,
            "nonlinear",
            freq.new_zeros(2, 4),
            freq.new_tensor([0, 1]),
            {"alpha": 0.5, "limit": 1 / 64},
        )
        self.assertEqual(value.tolist(), [[0.5] * 4, [0.0] * 4])
        self.assertEqual(active.tolist(), [True, False])
