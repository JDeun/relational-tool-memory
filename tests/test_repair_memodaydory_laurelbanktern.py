import unittest

import rtm_repair_memodaydory_laurelbanktern as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(374566001, 374566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        q = torch.full((2, 6), 1 / 6, dtype=torch.float64)
        l = q.new_zeros((2, 6, 2, 1, 1))
        r = q.new_zeros((2, 6, 1, 2, 1))
        l[:, 0:3, 0] = 1
        l[:, 3:6, 1] = 1
        r[0, 0:3, :, 0] = 1
        r[0, 3:6, :, 1] = 1
        r[1] = 0.5
        ledger = []
        x = own.project_mixture(q, l, r)
        y = own.project_mixture(q, l, r, True, ledger)
        torch.testing.assert_close(x, y)
        self.assertAlmostEqual(ledger[0][0], 0.5)
        self.assertAlmostEqual(ledger[0][1], 0.6931471805599453)
        self.assertAlmostEqual(ledger[1][0], 0.0)
        self.assertAlmostEqual(ledger[1][1], 0.0)
