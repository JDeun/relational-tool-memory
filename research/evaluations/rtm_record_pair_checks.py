"""Reachability and experience withdrawal invariants."""

import unittest

import numpy as np
import rtm_recheck_reach as reach
import rtm_record_pair_internal as internal
import torch

direct = internal.direct
fit = direct.fit


class WithdrawalChecks(unittest.TestCase):
    def test_legal_pairs(self):
        m = np.ones((4, 27))
        self.assertTrue(reach.reachable(m, -2 * m, True).all())
        fixed = reach.reachable(m, -2 * m, False)
        self.assertTrue(fixed[:, 0].all())
        self.assertEqual(fixed.sum(), 4)
        forced = reach.reachable(-m, m, False)
        self.assertTrue(forced[:, -1].all())
        self.assertEqual(forced.sum(), 4)

    def test_probability_boundaries(self):
        q = torch.tensor([0.0, 0.25, 1.0])
        torch.testing.assert_close(fit.discount(q, torch.zeros(3)), q)
        for s in [-1.0, 1.0]:
            a = fit.discount(q, torch.full_like(q, s))
            self.assertEqual(a[0], 0)
            self.assertEqual(a[2], 1)
            self.assertGreater((a[1] - q[1]) * s, 0)

    def test_reconstruct_both_records(self):
        rng = np.random.default_rng(100501)
        pair = rng.dirichlet(np.ones(6), size=(32, 2)).reshape(32, 2, 3, 2)
        x = direct.data.encode(pair)
        u, v = pair[..., 1].sum(-1).T
        q = pair[:, 1, 1].sum(-1)
        p, a = direct.predict(x, np.zeros(32))
        np.testing.assert_allclose(p, v + q * (u - v))
        np.testing.assert_allclose(a, q)
        m, d, z = fit.inputs(x.tolist(), "cpu")
        m2, d2, z2 = fit.inputs(x.tolist(), "cpu", True)
        torch.testing.assert_close(m[:, 16:24], m2[:, 24:32])
        torch.testing.assert_close(d, -d2)
        torch.testing.assert_close(z, z2)
        s = torch.linspace(-0.5, 0.5, 32)
        np.testing.assert_allclose(
            fit.combine(z, s), direct.predict(x, s.numpy())[0], rtol=1e-6, atol=1e-7
        )
        self.assertEqual(internal.train.DIGEST, direct.DIGEST)
