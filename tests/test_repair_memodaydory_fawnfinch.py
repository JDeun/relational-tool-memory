import unittest

import numpy as np
import rtm_repair_memodaydory_fawnfinch as t
import torch


class Read(unittest.TestCase):
    def test_no_leak(self):
        o, _z = t.g.panel(np.random.default_rng(88447), 3, 4)
        k = np.array([1, 2, 4, 8])
        p = np.ones((4, 4)) / 4
        a, b, c = t.features(o, k, p)
        self.assertTrue(torch.equal(a[:, :, 7].sum(1), torch.tensor(k)))
        self.assertEqual(c.shape, (4, 20))
        self.assertFalse(b.any())
        d = o.events.copy()
        d[np.arange(8) >= k[:, None]] ^= 1
        out = t.features(o._replace(events=d), k, p)
        for u, v in zip((a, b, c), out, strict=True):
            self.assertTrue(torch.equal(u, v))

    def test_controls(self):
        class Net:
            def layer(self, x, i):
                return x

        o, _ = t.g.panel(np.random.default_rng(88448), 0, 2)
        base = t.backbone(Net())
        inputs = t.features(o, np.ones(2, int), np.ones((2, 4)) / 4)
        p = [t.vec(np.ones(s)) for s in [(8, 8)] * 3 + [(4, 8), (20, 8)]]
        for m in t.MODES[:3]:
            x = t.hidden(base, inputs, p, m, (0, 0))
            self.assertTrue(torch.equal(x, base[1][2][:, -1].expand_as(x)))
