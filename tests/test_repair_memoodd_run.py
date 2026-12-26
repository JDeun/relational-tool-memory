import unittest

import numpy as np
import rtm_repair_memoodd_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class TestOdd(unittest.TestCase):
    def setUp(self):
        self.plan = r.src.plan(r.src.prior.ROWS)
        self.rec, _, _ = example()
        self.pair = torch.randn(7, 2, 8) * 0.2

    def test_mixed_term(self):
        z = r.square(Curve(), self.rec, "internal", self.pair, self.plan["sign"])
        expected = 0.4 * r.rms(self.rec["h"]).square() * self.pair.prod(1)
        torch.testing.assert_close(r.contrast(z), expected[:, :2])
        torch.testing.assert_close(r.contrast(z), -r.contrast(z[[2, 3, 0, 1]]))
        torch.testing.assert_close(r.contrast(z), -r.contrast(z[[1, 0, 3, 2]]))

    def test_missing(self):
        for side in (0, 1):
            x = self.pair.clone()
            x[:, side] = 0
            for m in ("internal", "external"):
                y = r.square(Curve(), self.rec, m, x, self.plan["sign"])
                self.assertFalse(r.contrast(y).any())

    def test_norm(self):
        self.pair[3] = 0
        s = r.normalize(self.pair, 0.05)
        self.assertFalse(s[3].any())
        np.testing.assert_allclose(
            s.numpy()[:3].var(axis=2) + s.numpy()[:3].mean(axis=2) ** 2,
            0.05**2,
            rtol=1.0e-5,
        )
