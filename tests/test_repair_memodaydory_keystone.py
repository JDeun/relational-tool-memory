import unittest

import rtm_repair_memodaydory_keystone as k
import torch


class KeystoneTest(unittest.TestCase):
    def test_independent(self):
        x = k.reference(k.y.GRID)
        for kind in k.b.REQUESTS:
            self.assertFalse(k.choose(x, kind, True).buy.any())

    def test_gain(self):
        x = torch.tensor([[0, 0, 0, 0, 0, 1, 0, 0, 0]], dtype=torch.double)
        plan = k.choose(x, "F")
        self.assertTrue(plan.buy.item())
        score = k.score(plan, x, "F")
        self.assertEqual(float(score["select"][0, -1]), 1 - 2 / 128)

    def test_expected(self):
        x = k.reference(k.y.GRID).mean(0, keepdim=True)
        p, z, a, b = k.conditional(x, True)
        torch.testing.assert_close(z, p[:, None] * a + (1 - p[:, None]) * b)

    def test_hidden(self):
        x = k.reference(k.y.GRID[:3])
        self.assertEqual(x[:, 4].tolist(), [-1, 0, 1])
