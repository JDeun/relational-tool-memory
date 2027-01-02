import unittest

import rtm_repair_memodaydory_clearhazelgull as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(344766001, 344766002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        yes = torch.eye(4, dtype=torch.float64)[None, :2]
        odds = torch.zeros((1, 1), dtype=yes.dtype)
        x = torch.zeros((1, 2), dtype=yes.dtype)
        live = torch.tensor([[1.0, 0.0]], dtype=yes.dtype)
        parts = yes, 1 / 3 * (1 - yes), odds, x, live, None
        self.assertLess(own.check_product(parts), 1e-10)
        p, w = own.predict(parts, 1)
        q, v = own.predict(parts, 1, "temporary")
        self.assertTrue(torch.equal(p[:, 0], q[:, 0]))
        self.assertGreater(w[0, 1], v[0, 1])
