import unittest

import rtm_repair_memodaydory_crane as c
import torch


class Beliefs(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros((1, 12), dtype=c.DT)
        self.prob = torch.tensor([0.75, 0.25], dtype=c.DT)

    def test_first(self):
        x = c.step(self.x, torch.tensor([1]), self.prob, 0)
        self.assertEqual(x[0, :9].tolist(), [0.5, 0.0, 0.0] * 3)
        self.assertTrue(torch.allclose(x[0, 9:].exp(), torch.ones(3, dtype=c.DT) / 2))

    def test_unrelated(self):
        x = c.step(self.x, torch.tensor([1]), self.prob, 0)
        y = c.step(x, torch.tensor([7]), self.prob, 1)
        self.assertEqual(y[0, :9].tolist(), [0.5, -0.5, 0.0] * 3)

    def test_reversal(self):
        x = c.step(self.x, torch.tensor([1]), self.prob, 0)
        y = c.step(x, torch.tensor([0]), self.prob, 0)
        self.assertAlmostEqual(float(y[0, 0]), 0)
        self.assertGreater(float(y[0, 11]), float(y[0, 9]))
        self.assertLess(float(y[0, 6]), 0)

    def test_equivalent(self):
        a, p = c.posterior(self.x)
        self.assertEqual(a.abs().max(), 0.0)
        self.assertEqual(p.sum(), 1.0)
