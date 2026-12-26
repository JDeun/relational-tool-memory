import unittest

import rtm_repair_memodaydory_marigold as m
import torch


class TestScaling(unittest.TestCase):
    def test_gain(self):
        x = torch.tensor([[[1.0, -0.25, 0.5, 1.0]]], dtype=m.d.DT)
        y, g = m.stagger(x)
        self.assertTrue(torch.equal(y / g, x))
        self.assertAlmostEqual(float(g[0, 0, 1]) ** 3, 2.0)
        self.assertAlmostEqual(float(g[0, 0, 2]) ** 3, 4.0)
        self.assertEqual(float(y[0, 0, 3]), 1.0)

    def test_margin(self):
        x = torch.tensor(
            [[[-0.125, 0.75, 0.25, 1.0], [0.125, -0.375, -0.375, 1.0]]], dtype=m.d.DT
        )
        z, g = m.stagger(x)
        code = m.v.recover(z, g, True)[0]
        self.assertEqual(int(code[0, 0]), 3)
        self.assertEqual(m.fox.screen(z, g, code, True).tolist(), [[False, True]])
