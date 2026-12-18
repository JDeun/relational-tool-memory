"""R1814. Invariance to reply identity and conservation at saturated strengths."""

import unittest

import numpy as np
import rtm_trust_receipt_preserve as learn
import torch


class PreserveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(181401)
        self.q = rng.uniform(0.01, 0.99, (16, 7))
        self.q = np.stack([self.q, 1 - self.q])
        self.z = rng.dirichlet(np.ones(8), size=(3, 16, 7))
        self.z[2] = (self.q[..., None] * self.z[:2]).sum(0)

    def test_identity(self):
        x = learn.encode(self.z, self.q)
        self.assertTrue(torch.equal(*x.chunk(2)))
        np.testing.assert_allclose(
            x[:112, :8].square().numpy(),
            abs(self.z[0] - self.z[1]).reshape(-1, 8),
            rtol=0,
            atol=5.1e-11,
        )
        broken = self.z.copy()
        broken[0, 0, 0] = broken[1, 0, 0]
        with self.assertRaises(AssertionError):
            learn.encode(broken, self.q)

    def test_probability_conservation(self):
        ctx = learn.context(self.z, self.q)
        q = torch.from_numpy(self.q).reshape(2, -1)
        rates = learn.trial.RATES[:, :, None]
        c = rates + (1 - 2 * rates) * q
        s = torch.linspace(-100, 100, 112, dtype=torch.double).repeat(2)
        p = learn.predict(ctx, s)
        a, m = ctx[:2]
        self.assertTrue((p >= torch.minimum(a, m) - 1e-12).all())
        self.assertTrue((p <= torch.maximum(a, m) + 1e-12).all())
        torch.testing.assert_close(
            (p.reshape(3, 2, -1) * c).sum(1), m[:, :112], atol=1e-12, rtol=0
        )

    def test_zero_and_withdraw(self):
        ctx = learn.context(self.z, self.q)
        s = torch.zeros(224, dtype=torch.double)
        torch.testing.assert_close(
            learn.predict(ctx, s),
            learn.trial.predict(learn.trial.context(self.z, self.q), s),
        )
        torch.testing.assert_close(learn.predict(ctx, s - 100), ctx[1])

    def test_control_order(self):
        import rtm_trust_receipt_preserve_score as grade

        ordered = grade.NAMES
        self.assertEqual(len(ordered), len(set(ordered)))
        self.assertEqual(len(ordered), 35)
        self.assertEqual(ordered[grade.score.NAMES.index("internal")], "prior_internal")
        self.assertEqual(ordered.index("internal"), 24)
        self.assertEqual(
            ordered.index("base_weight"), grade.score.NAMES.index("base_weight")
        )
