import unittest

import numpy as np
import rtm_repair_memodaydory_bloomtern as b
import torch


class Pending(unittest.TestCase):
    def test_analytic(self):
        rng = np.random.default_rng(78594001)
        w = b.d.draw(rng, 16, "meter")
        (u, v, mu, y), t = b.data(w, b.d.a.params())
        torch.testing.assert_close((u + v * y) / (1 + mu * y), t, atol=1.0e-12, rtol=0)

    def test_size(self):
        vals = b.init(np.random.default_rng(78594002))
        self.assertEqual(sum(z.numel() for z in vals), 72)
