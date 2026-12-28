import unittest

import numpy as np
import rtm_repair_memodaydory_copperweaver as m
import torch


class Propagation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(94799001)
        _, _, self.net, _ = m.b.i.j.r.init(94799002)
        self.x, _ = m.b.i.j.queries(rng, 16)
        self.p = m.capture(self.net, self.x)

    def test_step(self):
        p = self.p
        r = torch.full((16, 4), 0.75, dtype=self.x.dtype)
        after = m.write(p, r)
        y = m.tail(p, after)[0]
        direct = m.tail(p, p.normal)[0] + m.propagate(p)[:, -1] * r[..., None, None]
        torch.testing.assert_close(y, direct, rtol=0, atol=1e-12)
        out = m.patch(self.net, self.x, p, after, y)

        def replaced(q, k, v, d, beta):
            u = beta.clone()
            g = beta[:, 2, 2]
            u[:, 2, 2] = g + m.EPS * g * (1 - g) * r
            return m.recurrent(q, k, v, d, u)

        expected = m.Dory(self.net.c, self.net.w, replaced).layer(self.x, 2)
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)

    def test_causal(self):
        x = self.x.clone()
        x[:, 3] = -x[:, 3]
        other = m.capture(self.net, x)
        self.assertTrue(torch.equal(self.p.normal, other.normal))
        self.assertFalse(torch.equal(self.p.baseline[:, 3], other.baseline[:, 3]))
