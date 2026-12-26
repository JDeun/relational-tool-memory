import unittest

import rtm_carry_online_budget_confirmation_temporal_read as s
import torch


class TemporalRead(unittest.TestCase):
    def test_swap_both_axes(self):
        x = torch.arange(3 * 2 * 2 * 2 * 8).reshape(3, 2, 2, 2, 8)
        self.assertTrue(torch.equal(x, s.restored(x)))
        with self.assertRaises(ValueError):
            s.restored(x[:, 0])

    def test_input_contains_no_markers(self):
        exp = s.Temporal()
        x, ws, weights, _, _ = exp.inputs(s.history.DEST)
        self.assertEqual(ws.shape, (5, 2, 8, 8))
        self.assertFalse(x[..., 0, 1:4].any())
        self.assertFalse(x[..., 1, [1, 5, 6]].any())
        self.assertEqual(exp.probe.shape, (8, 2, 2))
        self.assertEqual(len(weights), 5)
