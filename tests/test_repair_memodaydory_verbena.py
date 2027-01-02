import unittest

import rtm_repair_memodaydory_verbena as v
import torch


class TestRatio(unittest.TestCase):
    def test_negative_gate(self):
        g = torch.tensor([[[-2, 1, -1, 0.25]]], dtype=v.DT)
        expected = torch.tensor([[[0.125, -0.75, 0.25, 1.0]]], dtype=v.DT)
        for low in (False, True):
            codes, flags, _, scores, _ = v.recover(2 * g * expected, g, low)
            self.assertEqual(codes.item(), 2)
            self.assertFalse(flags.item())
            self.assertTrue(torch.equal(scores, expected[:, :, :3]))

    def test_unsafe(self):
        x = torch.ones(1, 1, 4, dtype=v.DT)
        _, b, unsafe, _, _ = v.recover(x, x * 0, True)
        self.assertTrue(unsafe.item())
        self.assertTrue(b.item())

    def test_near(self):
        x = torch.ones(1, 1, 4, dtype=v.DT)
        z = torch.tensor([[[0.5, 0.5625, 0.1, 1]]], dtype=v.DT)
        self.assertTrue(v.recover(z, x, False)[1].item())
