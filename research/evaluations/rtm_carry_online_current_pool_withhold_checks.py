"""Check endpoints, actual gradients and history accounting for R2808."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_withhold_score as test
import torch


class Withhold(unittest.TestCase):
    def test_endpoints(self):
        z = torch.tensor([0.0, 1.0, 0.5, 0.5, 0.5], dtype=torch.float64)
        s = torch.tensor(
            [10.0, -10.0, -1.0, 0.0, 1.0], dtype=z.dtype, requires_grad=True
        )
        a = test.fit.withhold(z, s)
        np.testing.assert_array_equal(a.detach().numpy(), [0.0, 1.0, 0.0, 0.5, 1.0])
        a.sum().backward()
        np.testing.assert_array_equal(s.grad.numpy(), [0.0, 0.0, 0.0, 1.0, 0.0])

    def test_formula(self):
        rng = np.random.default_rng(280501)
        z = rng.random((2, 9, 64))
        s = rng.normal(size=z.shape)
        z[0, 0, :3] = [0.0, 1.0, 1e-200]
        expected = test.choice(z, s)
        np.testing.assert_allclose(
            test.fit.withhold(torch.from_numpy(z), torch.from_numpy(s)).numpy(),
            expected,
            rtol=0,
            atol=1e-13,
        )
        self.assertTrue((np.diff(test.choice(np.linspace(0, 1, 501), 0.25)) >= 0).all())

    def test_resumption(self):
        a = np.array(
            [[[1.0, 0.5, 0.0], [1.0, 1.0, 0.75], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]]
        )
        valid = np.ones_like(a, dtype=bool)
        valid[0, 2, 2] = False
        w = np.array([0.5, 0.25, 0.125, 0.125])[None, :, None]
        p = test.actions(a, valid, w)
        self.assertEqual(p["weightedHeldPaths"], 0.75)
        self.assertEqual(p["weightedResumedPaths"], 0.75)
        self.assertEqual(p["weightedFullyResumedPaths"], 0.5)
        self.assertAlmostEqual(p["held"] + p["adjusted"] + p["fullyUsed"], 1.0)

    def test_zero_relation(self):
        rng = np.random.default_rng(280502)
        x = rng.normal(size=(4, 64, 20))
        x[..., 15] = rng.random((4, 64))
        c = rng.normal(size=20)
        t = rng.normal(size=(4, 20))
        a = test.fit.strength(
            *(torch.from_numpy(v) for v in (np.zeros((4, 4)), t, c, x))
        )
        np.testing.assert_allclose(
            a.numpy(), test.choice(x[..., 15], x @ c), atol=1e-13, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
