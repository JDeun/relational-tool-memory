import unittest
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_source_fusion as f
import torch


class Fake:
    def features(self, z, kind):
        return f.features(None, "direct", z)


class FusionTest(unittest.TestCase):
    def test_normalization_is_fit_only_on_original(self):
        x = torch.randn(5, 32, 32, dtype=f.FP)
        z, m, r = f.normalize(x)
        x[1:] *= 300.0
        b, n, t = f.normalize(x)
        self.assertTrue(torch.equal(z[0], b[0]))
        self.assertTrue(torch.equal(m, n))
        self.assertTrue(torch.equal(r, t))
        self.assertAlmostEqual(float(z[0].square().mean()), 1.0)

    def test_controls_and_zero_paths(self):
        x = torch.randn(5, 32, 32, dtype=f.FP)
        y = torch.randn_like(x)
        params = f.init(4)
        _, writes, _ = f.predict(Fake(), params, "hidden", x, y)
        _, ablation = f.intervene(Fake(), params, writes)
        self.assertTrue(ablation[0].eq(0).all())
        _, a, _ = f.predict(Fake(), params, "individual", x, y)
        _, b, _ = f.predict(Fake(), params, "individual", x, y * 30.0)
        self.assertTrue(torch.equal(a, b))
        for method in ("sham", "swap"):
            idx = f.permutation(method)
            self.assertTrue(torch.equal(idx[idx], torch.arange(32)))
        with patch.object(f, "STEPS", 2):
            w, h = f.fit(Fake(), "hidden", x[0], y[0], torch.ones(32, dtype=f.FP), 4)
            self.assertEqual(h.shape, (2, 2))
            self.assertEqual(sum(u.numel() for u in w), 545)
