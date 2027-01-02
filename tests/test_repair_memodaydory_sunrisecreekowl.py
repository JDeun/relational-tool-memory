import unittest

import rtm_repair_memodaydory_sunrisecreekowl as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(358566001, 358566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        x = torch.full((1, 4, 14), 0.5, dtype=torch.float64)
        y = x.clone()
        y[0, 2, 10] = 0.8
        r = own.record(y, x, [2])
        self.assertAlmostEqual(r[0, -1, 8].item(), 0.8)
        self.assertTrue(torch.equal(r[:, :2], x[:, :2]))
        self.assertAlmostEqual(own.record(y, x, [2], sign=-1)[0, -1, 8].item(), 0.2)
        self.assertTrue(torch.allclose(own.record(y, x, [2], reference=True), r))
