import unittest

import rtm_repair_memodaydory_mistcanopyrail as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(394366001, 394366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Fraction()
        x = torch.tensor([0.0, 0.17, 1.0], dtype=torch.float64)
        for k in range(19):
            torch.testing.assert_close(
                p.rate(k, x, None, None, None, None), 0 * x + k / 18
            )
        self.assertEqual(p.rules()[-1], "trained")
        self.assertEqual(p.options(), [own.TWO] * 20)
        p.index = 3
        p.direct_index = 8
        self.assertEqual(p.controls()["direct_policy"], (own.JOINT, 3))
        self.assertEqual(p.controls()["direct_reference"], (own.JOINT, 8))
