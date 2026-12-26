"""Joint reader checks covering gradients, symmetry, probabilities and decisions."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_joint_score as score
import torch

fit = score.fit


class Joint(unittest.TestCase):
    def test_readout(self):
        rng = np.random.default_rng(2491)
        s = rng.normal(size=(3, 5, 4))
        x = rng.normal(size=(3, 5, 64, 14))
        for n in (1, 5):
            t = rng.normal(size=(n, 14))
            q = score.predict(s, t, x)
            a = fit.alpha(*(torch.from_numpy(v) for v in (s, t, x)))
            np.testing.assert_allclose(a.numpy(), q, atol=1e-13, rtol=0)
            np.testing.assert_array_equal(
                score.predict(s * 0, t, x), score.predict(s, t[:1], x)
            )

    def test_mlp(self):
        for k, n in fit.WIDTH.items():
            w, t = fit.initialize(k)
            self.assertEqual(w.numel(), 21 * n + 4)
            x = torch.ones((3, 2, 8), dtype=fit.D)
            z = fit.read(None, x, w.requires_grad_(), k)
            self.assertTrue((z == 0).all())
            a = fit.alpha(z, t, torch.ones((3, 1, 14), dtype=fit.D))
            a.sum().backward()
            self.assertGreater(float(abs(w.grad).max()), 0.0)

    def test_derivative(self):
        t = fit.initialize("internal")[1].requires_grad_()
        x = torch.ones((2, 4, 14), dtype=fit.D)
        z = torch.zeros((2, 4), dtype=fit.D, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(lambda a, b: fit.alpha(a, b, x), (z, t))
        )

    def test_controls(self):
        self.assertEqual(len(set(score.MAIN)), 12)
        self.assertNotIn("internal", score.MAIN)
        rows = {i: {"lower": 0.001} for i in range(48)}
        p = {
            i: {"protected": {k: {"mean": 0.0} for k in score.score.PROTECT}}
            for i in [0, 1]
        }
        self.assertTrue(score.decide(rows, p))
        for bad in (None, -0.1, 0.0):
            rows[12]["lower"] = bad
            self.assertFalse(score.decide(rows, p))
        rows[12]["lower"] = 0.1
        p[1]["protected"]["fault"]["mean"] = -0.1
        self.assertFalse(score.decide(rows, p))


if __name__ == "__main__":
    unittest.main()
