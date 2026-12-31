import unittest

import rtm_repair_memodaydory_dawnbeachwren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(386366001, 386366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Relative()
        p.cut = [0.5, 0.3, 0.1, -0.15, -0.2, 0.2, 0.0, 0.0]
        z = torch.tensor([0.4, 0.4, 0.1, 0.8], dtype=torch.float64)
        fresh = torch.tensor([True, False, True, False])
        used = torch.tensor([True, True, False, False])
        flags = p.signals(z, z, z)[0]
        self.assertFalse(flags.any())
        self.assertEqual(
            p.choose(fresh, used, flags, z, z, z).tolist(), [True, False, False, True]
        )
        a = own.interpolate([[[0, [2.0, [1.0, 0.0]], [4.0, [0.0, 1.0]]]]], 0.2)
        self.assertAlmostEqual(a[0][0][2][1][0], 0.5)
