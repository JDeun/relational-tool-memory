"""Conflict attribution, exact mixture identities and bounded outcome-trained trust."""

import unittest

import numpy as np
import rtm_conflict as conflict
import rtm_experience_gate as gate
import torch


class GateChecks(unittest.TestCase):
    def test_conditional_mixture(self):
        rng = torch.Generator().manual_seed(77401)
        m = torch.rand((2, 16), generator=rng, dtype=torch.float64)
        a, b = m / m.sum(1, keepdim=True)
        for r in (0, 0.13, 0.5, 1):
            for reply in (0, 1):
                gap, shift, *_, v = conflict.update(r, a, b, reply)
                self.assertGreaterEqual(gap * shift, -1e-15)
                self.assertAlmostEqual(v, float(conflict.delayed.conditional(r * a + (1 - r) * b)[reply]), places=12)
                self.assertAlmostEqual(conflict.update(r, a, a, reply)[1], 0, places=12)

    def setUp(self):
        rng = np.random.default_rng(77502)
        n = gate.N
        a, b, r = rng.random((3, 2 * n))
        self.x = np.column_stack([a, b, r * a + (1 - r) * b, r])
        self.ctx = np.arange(2 * n) % 4
        self.y = rng.integers(0, 2, n)
        self.f = rng.normal(size=(2 * n, 16))

    def test_cells_and_contexts(self):
        rows = gate.encode(self.x, self.ctx)
        masses = np.asarray([row[1] for row in rows])
        np.testing.assert_allclose(masses.sum(1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(masses[:, 1::2].sum(1), self.x[:, 2], atol=1e-12, rtol=0)
        np.testing.assert_allclose(masses.reshape(-1, 4, 4)[:, :, :2].sum((1, 2)), self.x[:, 3], atol=1e-12, rtol=0)

    def test_no_future_feature_scaling(self):
        p, off, setting = gate.tune(self.x, self.ctx, self.y, self.f)
        self.f[-1] *= -100
        q, off2, setting2 = gate.tune(self.x, self.ctx, self.y, self.f)
        self.assertEqual(setting, setting2)
        np.testing.assert_array_equal(p[:-1], q[:-1])
        np.testing.assert_array_equal(off, off2)
        bounds = self.x[gate.N :, :2]
        for z in (p, q, off):
            self.assertTrue(np.all((z >= bounds.min(1) - 1e-12) & (z <= bounds.max(1) + 1e-12)))

    def test_no_disagreement_no_effect(self):
        self.x[:, 1:3] = self.x[:, 0:1]
        p, off, _ = gate.tune(self.x, self.ctx, self.y, self.f)
        np.testing.assert_array_equal(p, off)
        np.testing.assert_array_equal(p, self.x[gate.N :, 0])


if __name__ == "__main__":
    unittest.main()
