"""R2712. Differentiable regime heads, shared controls and independent prediction."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_conditional_score as run
import torch

fit = run.fit


class Conditional(unittest.TestCase):
    def test_endpoints(self):
        pair = torch.tensor([[[0.1, 0.4, 0.7], [0.6, 0.8, 0.2]]], dtype=torch.float64)
        for a, v in (
            ([0, 0, 0], 0.1 * 0.4 + 0.9 * 0.7),
            ([1, 1, 1], 0.6 * 0.8 + 0.4 * 0.2),
            ([1, 0, 1], 0.6 * 0.4 + 0.4 * 0.2),
            ([1, 0, 0], 0.6 * 0.4 + 0.4 * 0.7),
        ):
            strength = pair.new_tensor([a])
            self.assertAlmostEqual(float(fit.blend(pair, strength)[0]), v)

    def test_shapes(self):
        for k in fit.FIT:
            w, t = fit.initialize(k)
            expected, base = fit.joint.initialize(fit.kind(k))
            torch.testing.assert_close(w, expected)
            torch.testing.assert_close(t[0], base)
            self.assertEqual(len(t), 1 if k == "shared" else 3)
            if len(t) > 1:
                self.assertEqual(t[:, 0, 0].tolist(), [2.2, -2.2, 2.2])
        self.assertEqual(len(set(run.MAIN)), 15)

    def test_gradients(self):
        rng = np.random.default_rng(271201)
        pair = torch.from_numpy(rng.random((2, 3, 2, 3)))
        x = torch.from_numpy(rng.normal(size=(2, 3, 14)))
        for k in ("internal", "shared"):
            t = fit.initialize(k)[1].requires_grad_()
            z = torch.from_numpy(rng.normal(size=(2, 4))).requires_grad_()

            def fn(s, w):
                return fit.blend(pair, fit.strength(s, w, x))

            self.assertTrue(torch.autograd.gradcheck(fn, (z, t), fast_mode=True))
            for g in torch.autograd.grad(fn(z, t).sum(), (z, t)):
                self.assertGreater(float(abs(g).max()), 0.0)

    def test_independent_prediction(self):
        rng = np.random.default_rng(271202)
        pair = rng.random((4, 3, 5, 2, 3))
        x = rng.normal(size=(4, 3, 5, 14))
        s = rng.normal(size=(4, 3, 4))
        for k in ("internal", "shared", "constant"):
            t = fit.initialize(k)[1].numpy()
            out, _ = run.predict(s, t, x, pair)
            self.assertTrue((out >= 0).all() and (out <= 1).all())
            if k == "constant":
                np.testing.assert_array_equal(out, run.predict(-s, t, x, pair)[0])


if __name__ == "__main__":
    unittest.main()
