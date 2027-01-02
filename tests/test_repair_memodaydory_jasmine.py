import unittest

import rtm_repair_memodaydory_jasmine as j
import torch


class TestRead(unittest.TestCase):
    def test_axes(self):
        state = torch.ones((1, 4, 3, 2), dtype=j.d.DT)
        r = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=j.d.DT)
        m = torch.tensor([[0.5, 0.0, -0.25]], dtype=j.d.DT)
        out = j.internal(state, r, m)
        torch.testing.assert_close(
            out, torch.tensor([[[0.5, 1.0, -0.25]]], dtype=j.d.DT)
        )
        self.assertTrue(bool((state == 1).all()))
        with self.assertRaises(ValueError):
            j.internal(state, r * 0, m)

    def test_equal(self):
        code, mask = j.decide(torch.tensor([[[0.0, 1.0, -1.0]]]))
        self.assertTrue(mask.item())
        self.assertEqual(code.item(), 3)

    def test_almost_zero(self):
        code, mask = j.decide(torch.tensor([[[0.0, 0.0, 0.0]]]))
        self.assertTrue(mask.item())
        self.assertEqual(code.item(), 0)
