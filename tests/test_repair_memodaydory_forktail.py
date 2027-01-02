import unittest

import rtm_repair_memodaydory_forktail as t
import torch


class Checks(unittest.TestCase):
    def test_one_copy(self):
        both = torch.tensor([[1.0, 1.0], [-1.0, -1.0]], dtype=t.D)
        law, active = t.calibrated(both)
        self.assertEqual(active, 4.0)
        self.assertGreater(law.c[2], 0.0)
        self.assertAlmostEqual(sum(law.c), 1.0)

    def test_balanced(self):
        v = torch.tensor(
            [[1.0, 1.0]] * 5 + [[-1.0, -1.0]] * 4 + [[1.0, -1.0]] * 7, dtype=t.D
        )
        law, a = t.calibrated(v)
        self.assertEqual(a, 0.5)
        self.assertEqual(law.c, (0.3125, 0.1875, 0.5))

    def test_controls(self):
        obs = t.instrument(
            torch.tensor([0.0, 1.0, -1.0], dtype=t.D), 113, "decoded", 0.5
        )
        a = obs("fixed")
        for k in t.PLANS:
            self.assertTrue(torch.all(obs(k).abs() == 1))
        self.assertTrue(torch.equal(a, obs("fixed")))
