import unittest

import numpy as np
import rtm_repair_memodaydory_aspencrane as a
import torch


class ChangedResidual(unittest.TestCase):
    def test_matrix(self):
        rng = np.random.default_rng(93599001)
        x = a.b.vec(rng.normal(size=(32, 8)))
        r = a.b.vec(rng.uniform(-0.74, 0.74, (32, 4)))
        d = a.b.vec(rng.normal(size=(8, 4)))
        inv = torch.linalg.pinv(d)
        y = a.transform(x, r, d, inv)
        torch.testing.assert_close(
            y, a.transform(x, r, d, inv, True), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(
            a.recover(y, x, d), r * (x @ d).sign(), atol=1e-10, rtol=0
        )
        self.assertTrue(torch.equal(x, a.transform(x, r * 0, d, inv)))

    def test_zero(self):
        rng = np.random.default_rng(93599002)
        d = a.b.vec(rng.normal(size=(8, 4)))
        z = torch.zeros((5, 8), dtype=d.dtype)
        self.assertEqual(a.recover(z, z, d).abs().sum().item(), 0.0)
