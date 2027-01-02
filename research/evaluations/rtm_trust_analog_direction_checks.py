"""R1846. Check loss directions and controlled pair alignment."""

import unittest

import rtm_trust_analog_direction as fit
import torch


class Direction(unittest.TestCase):
    def test_gradients(self):
        s = torch.zeros(4, 4, dtype=torch.float64, requires_grad=True)
        j = torch.full((3, 2, 4, 4, 2), 0.125, dtype=s.dtype)
        stage = torch.arange(4)
        y = torch.ones(4)
        delta = fit.objective(j, s, y, stage) - fit.original(j, s, y, stage)
        expected = ((stage == 1) | (stage == 2)).double() * (0.25 * 0.25 * 896 / 138)
        torch.testing.assert_close(delta, expected.expand_as(delta))
        delta.sum().backward()
        self.assertLess(s.grad[1, 1], 0)
        self.assertGreater(s.grad[2, 1], 0)
        torch.testing.assert_close(s.grad[:, 1], -s.grad[:, 2])
        self.assertEqual(s.grad[[0, 3]].abs().max(), 0)

    def test_pairing(self):
        stage = torch.zeros(896, dtype=torch.int64)
        stage[:69] = 1
        stage[224:293] = 2
        x = torch.zeros(8, 896, 72)
        x[7, 292, 1] = -1
        x[3, 293, 0] = 1
        gap = fit.paired(x, stage)
        self.assertEqual(gap.sum(), 1)
        self.assertEqual(gap[7, 68], 1)
