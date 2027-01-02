import unittest

import rtm_repair_memodaydory_orchidpinewren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(390366001, 390366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Evidence()
        u = torch.tensor([[0.8, 0.2]], dtype=torch.float64)
        r = u.flip(1)
        self.assertTrue(torch.equal(p.move(r, u, u, 1.0), u))
        self.assertTrue(torch.equal(p.move(r, u, r, 1.0), r))
        neutral = torch.ones_like(r) * 0.5
        self.assertTrue(torch.equal(p.move(r, u, neutral, 1.0), r))
        self.assertTrue(torch.equal(p.move(r, u, u, 1.0, True), r))
