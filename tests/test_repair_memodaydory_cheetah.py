import unittest

import rtm_repair_memodaydory_cheetah as c
import torch


class Margins(unittest.TestCase):
    def test_powers(self):
        z = torch.tensor([[1.0, -2.0]], dtype=c.DT)
        rad, bad = c.enclosure(z, z.new_tensor([2.0, -1.0]))
        self.assertAlmostEqual(float(rad.item()), 1 / 64)
        self.assertFalse(bool(bad.item()))

    def test_round(self):
        raw = torch.arange(1, 81, dtype=c.DT).reshape(-1, 4) / 17
        d = raw.new_tensor([1.0, -2.0, 3.0, -4.0])
        radius, bad = c.enclosure(raw, d)
        self.assertFalse(bool(bad.any()))
        self.assertTrue(
            bool((((raw - raw.bfloat16().double()) @ d).abs() <= radius).all())
        )

    def test_zero(self):
        u = torch.zeros(1, 4, dtype=c.DT)
        self.assertTrue(bool(c.enclosure(u, u[0])[1].item()))
        self.assertEqual(c.code(u[0] > 0), "0000")

    def test_inputs(self):
        ids, w = c.batch({"counts": [[1, 0, 2, 4]]})
        self.assertEqual(tuple(ids.shape), (64, 8))
        self.assertEqual(ids[0].tolist(), [25] * 4 + [7, 8, 9, 27])
        self.assertEqual(ids[-1].tolist(), [26] * 4 + [10, 11, 12, 27])
        self.assertEqual(w[0].tolist(), [2, 1, 3, 5])
