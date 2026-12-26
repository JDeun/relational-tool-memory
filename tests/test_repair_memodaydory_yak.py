import unittest

import rtm_repair_memodaydory_yak as y
import torch


class TestMargins(unittest.TestCase):
    def test_tie(self):
        events = torch.tensor([[[-1, 1], [-1, 1], [1, 1], [1, 1]]], dtype=torch.double)
        w = torch.ones(1, 4, dtype=torch.double)
        self.assertEqual(y.score(events, w).tolist(), [[-0.1, 0.7]])
        with self.assertRaises(ValueError):
            y.score(events, -w)

    def test_rounding(self):
        axis = torch.tensor([[1.0, 2.0], [-2.0, 0.0]], dtype=torch.double)
        x = torch.tensor([[1.0 + 2**-9, -1.0 + 2**-10]], dtype=torch.double)
        radius, bad = y.interval(x, axis)
        self.assertFalse(bool(bad.any()))
        self.assertTrue(
            bool((((x - x.bfloat16().double()) @ axis).abs() <= radius).all())
        )

    def test_temporary(self):
        s = torch.ones(1, 4, 3, 2)
        d = torch.tensor([[-0.5, 0.5]])
        v = y.temporary(s, d)
        self.assertTrue(bool((s == 1).all()))
        self.assertTrue(torch.equal(v[:, 0, 0], d))
        self.assertEqual(int(v[:, 0, 1:].abs().sum()), 0)
        self.assertTrue(torch.equal(v[:, 1:], s[:, 1:]))
