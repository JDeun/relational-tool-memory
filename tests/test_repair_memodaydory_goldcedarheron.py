import unittest

import rtm_repair_memodaydory_goldcedarheron as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(394166001, 394166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Feedback()
        x = torch.tensor([0.0, 0.25, 1.0], dtype=torch.float64)
        for name, expected in (("zero", 0 * x), ("one", 0 * x + 1), ("trained", x)):
            torch.testing.assert_close(
                p.rate(name, x, None, None, None, None), expected
            )
        self.assertEqual(len(set(p.options())), 20)
        self.assertEqual(p.rules(), ["trained"] * 20)
