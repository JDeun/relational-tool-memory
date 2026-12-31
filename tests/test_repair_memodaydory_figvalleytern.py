import unittest

import rtm_repair_memodaydory_figvalleytern as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(344566001, 344566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trace"]), 20)

    def test_control(self):
        p = torch.ones((1, 2, 1, 2, 2), dtype=torch.float64) / 8
        p[0, 0, 0, 0] = 0.2
        p[0, 0, 0, 1] = 0.05
        prior = p.sum((-2, -1))
        plain = torch.ones((1, 1, 2, 2), dtype=p.dtype)
        x = plain.clone()
        x[:, :, 0] = 0.25
        post = (p * x[:, None]).sum((-2, -1))
        d = own.b.change(prior, post)
        u, v = own.split(d, p, x, plain, prior, post)
        self.assertTrue(torch.equal(v, d) and not u.any())
        u, v = own.split(d, p, x, x, prior, post)
        self.assertTrue(torch.equal(u, d) and not v.any())
