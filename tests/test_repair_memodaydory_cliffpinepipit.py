import unittest

import rtm_repair_memodaydory_cliffpinepipit as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(396566001, 396566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Saturated()
        h = torch.tensor([[-1.0, -0.01, 0.0, 0.01, 1.0]], dtype=torch.float64)
        u = own.scale(h)
        self.assertLess(float(u.abs().max()), 0.5)
        torch.testing.assert_close(u.sign(), h.sign())
        self.assertAlmostEqual(float(u[0, 3]), 0.5 / (2**0.5))
        for k, expected in ((2, u), (4, -u), (3, 0 * u)):
            torch.testing.assert_close(
                p.bias(torch.tensor([k]), 5, torch.tensor([5]), h, None, None), expected
            )
            torch.testing.assert_close(
                p.bias(torch.tensor([k]), 4, torch.tensor([5]), h, None, None), 0 * u
            )
