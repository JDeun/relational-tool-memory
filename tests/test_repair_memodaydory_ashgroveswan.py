import unittest

import rtm_repair_memodaydory_ashgroveswan as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(354166001, 354166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        zero = torch.zeros((1, 2, 2, 1, 2, 1), dtype=torch.float64)
        zero[0, 0, 0, 0, 0, 0] = zero[0, 1, 1, 0, 1, 0] = 0.5
        j, k = own.collapse(zero, 0.5)
        approx = own.release(j, k)
        loss, visible, err = own.certificate(zero, approx, zero.sum(4))
        self.assertAlmostEqual(float(loss.sum()), 0.5)
        self.assertAlmostEqual(float(visible.sum()), 0.5)
        self.assertAlmostEqual(err, 0.0)
        self.assertTrue(torch.equal(j, approx.sum(2)))
