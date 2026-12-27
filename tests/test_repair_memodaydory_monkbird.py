import unittest

import rtm_repair_memodaydory_monkbird as m
import torch


class Fixed(unittest.TestCase):
    def test_inverse(self):
        z = torch.zeros((224, 3), dtype=torch.long)
        z[:99, 0] = 1
        a = m.infer(z, 19 / 56, 13 / 16, 0, True)
        self.assertAlmostEqual(a[0], 0.625)
        self.assertAlmostEqual(a[1], 0.25)

    def test_controls(self):
        k = torch.zeros(16, dtype=torch.long)
        out = torch.tensor([0] * 7 + [1] * 3 + [2] * 6)
        self.assertEqual(m.correct_channel(k, k + 1, out), (0.5, 0.125))

    def test_posterior(self):
        z = torch.zeros((2, 3), dtype=torch.long)
        self.assertTrue(
            torch.allclose(m.posterior(z, 0.5, 1.0), m.law(0.5).expand(2, 8))
        )
        self.assertEqual(m.patterns(z), (0.625, 1.0))
