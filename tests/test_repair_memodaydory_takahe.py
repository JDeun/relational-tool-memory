"""TAKAHE checks of orientation, simultaneous updates and ring saturation."""

import unittest

import rtm_repair_memodaydory_takahe as t
import torch


class Hand(unittest.TestCase):
    def test_ring(self):
        key = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
        values = key.new_tensor([[[2, 4, 8], [2, 4, 8]]])
        beta = key.new_full((1, 2), 0.5)
        r = key.new_zeros(1)
        expected = key.new_tensor([[[2.0, 4.0, 4.5], [4.0, 7.125, 7.25]]])
        for fn in (t.dense, t.cone):
            torch.testing.assert_close(fn(key, key, values, beta, r), expected)

    def test_saturated(self):
        self.assertEqual(t.cone_widths(2, 3), [(2, 2), (2, 2), (2, 1)])
        key = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
        v = key.new_tensor([[[0, 1], [1, 0], [2, 1]]])
        beta = key.new_full((1, 3), 0.5)
        inputs = (key, key, v, beta, key.new_tensor([0.25]))
        torch.testing.assert_close(t.cone(*inputs), t.dense(*inputs))

    def test_costs(self):
        cost = t.costs(4, 2)["cone"]
        self.assertEqual(cost["updates_by_step"], [12, 8])
        self.assertEqual(cost["record_revisits"], 6)
        self.assertEqual(cost["updates_per_original_column"], 5)
