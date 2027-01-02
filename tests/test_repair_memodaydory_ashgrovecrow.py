import unittest

import rtm_repair_memodaydory_ashgrovecrow as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(362566001, 362566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        r = torch.eye(10, dtype=torch.float64).reshape(10, 1, 1, 10, 1)
        for sign, rate in ((-1.0, 0.0), (0.0, 0.1), (1.0, 1.0)):
            g = r.new_full((10, 1, 1), sign)
            self.assertAlmostEqual(own.rate(g).mean().item(), rate)
            new = own.shift(r, g)
            self.assertTrue(
                torch.allclose(new, own.shift(r, g, True), rtol=0, atol=1.0e-14)
            )
            self.assertTrue(torch.allclose(new.sum(3), torch.ones_like(g)[:, None]))
            self.assertTrue(new.min() >= 0.0)
            if sign == -1:
                self.assertTrue(torch.equal(new, r))
