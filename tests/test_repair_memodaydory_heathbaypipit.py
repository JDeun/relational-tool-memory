import unittest

import rtm_repair_memodaydory_heathbaypipit as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(384166001, 384166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Gain()
        e = [[[4, 0.5, 0.0, 0.25], [5, 0.5, 0.0, 0.25], [6, 0.8, 0.0, 0.5]]]
        a = [0.5, [0.25, 0.75, 0.0, 0.0]]
        b = [0.5, [0.75, 0.25, 0.0, 0.0]]
        gold = torch.zeros((1, 7), dtype=torch.long)
        gold[0, 4] = 1
        cuts = p.fit_branches(e, [[[4, a, b]]], gold)
        self.assertAlmostEqual(cuts[3], 1.0)
        z = torch.tensor([0.5], dtype=torch.float64)
        self.assertTrue(p.signals(z, z, z)[0].item())
        gold[0, 5] = 1
        self.assertAlmostEqual(p.fit_branches(e, [[[4, a, b]]], gold)[3], -1.0)
        self.assertFalse(p.signals(z, z, z)[0].item())
