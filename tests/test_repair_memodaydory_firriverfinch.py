import unittest

import rtm_repair_memodaydory_firriverfinch as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(344966001, 344966002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = torch.eye(4, dtype=torch.float64)
        q = torch.cat([p[None], p.flip(0)[None]])
        w = torch.tensor([[1.0, 0.0, 0.5, 0.75]], dtype=p.dtype)
        y = own.mix(q, w)[0]
        self.assertTrue(torch.equal(y[0], p[0]))
        self.assertTrue(torch.equal(y[1], p[2]))
        self.assertTrue(torch.equal(y[2], (p[2] + p[1]) / 2))
