import unittest

import rtm_repair_memodaydory_cloudoakpipit as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(352366001, 352366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        r = own.Rule()
        p = torch.tensor([[0.3, 0.7], [0.6, 0.4]], dtype=torch.float64)
        old = p.flip(1)
        q = p[:, 0]
        start = old[:, 0]
        z = q * 0.5
        a = r.features(q, start, old, p, z, False)
        b = r.features(q, start, old.flip(1), p.flip(1), z, False)
        self.assertTrue(torch.equal(a.flip(1), b))
        w = torch.arange(36, dtype=q.dtype) / 18
        self.assertTrue(torch.allclose(r.activation(a, w).flip(1), r.activation(b, w)))
        x = own.Substitute(r, "observed")
        self.assertTrue(
            torch.equal(
                x.features(q, start, old, p, z, False),
                x.features(start, q, old, p, z, False),
            )
        )
