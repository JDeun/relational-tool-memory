import unittest

import numpy as np
import rtm_repair_memodaydory_bluefulmar as a
import torch


class Sharing(unittest.TestCase):
    def test_shared(self):
        rng = np.random.default_rng(117999001)
        _, _, base, _ = a.g.b.i.j.r.init(117999002)
        head = a.g.b.vec(rng.normal(size=(8, 6)))
        maps = a.gate.layout(base, head)
        x = a.g.b.vec(rng.normal(size=(16, 8, 8)))
        cache = a.Shared(base, maps)
        self.assertFalse(cache.match(x))
        x[:, :7] = x[:1, :7].clone()
        self.assertTrue(cache.match(x))
        for j in (0, 1):
            y, _s = cache.apply(x, j)
            torch.testing.assert_close(
                y, a.gate.group(base, x, maps[1][j]), rtol=0, atol=1.0e-12
            )
        self.assertEqual(cache.size(), 1024)
        self.assertTrue(cache.match(x))
        x[:, 0] *= -1
        self.assertTrue(cache.match(x))
        self.assertEqual(len(cache.saved), 0)
