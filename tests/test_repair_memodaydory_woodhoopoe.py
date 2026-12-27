import unittest

import rtm_repair_memodaydory_woodhoopoe as h
import torch


class Reports(unittest.TestCase):
    def test_post(self):
        y = torch.tensor([[0, 1, 2], [2, 2, 2]])
        p = h.priors(y, 1.0, 0.0)
        self.assertTrue(torch.equal(p["joint"][0], p["independent"][0]))
        self.assertTrue(torch.equal(p["joint"][1], p["first"][1]))
        self.assertAlmostEqual(float(h.NEW.sum()), 1.0)
        self.assertAlmostEqual(h.estimate(y[1:]), 1.0)

    def test_plan(self):
        p = torch.ones((2, 8), dtype=h.n.D) / 8
        x = torch.ones((2, 2, 8), dtype=h.n.D)
        x[0, 1, 2] = 0
        self.assertEqual(h.plan(p, x).tolist(), [True, False])
