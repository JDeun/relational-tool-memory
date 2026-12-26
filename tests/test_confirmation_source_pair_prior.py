import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_prior as prior


class TestPairPrior(unittest.TestCase):
    def test_mixture(self):
        k = np.array([0.0, 0.5, 2.0, 3.75, 4.0])
        yes, no = prior.likelihood(4, k)
        p = prior.beta.predict(4, k[:, None, None], np.arange(9)[:, None], np.arange(5))
        np.testing.assert_allclose(
            prior.mix(yes, no, 1.0), p[..., 0], rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            prior.mix(yes, no, 0.5), p[..., 2], rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            prior.mix(yes, no, 0.8),
            prior.mix(yes, no, 0.2)[:, ::-1],
            rtol=0,
            atol=1e-14,
        )
        with self.assertRaises(ValueError):
            prior.mix(yes, no, 1.01)

    def test_neutral_old(self):
        w = prior.law(4, prior.RATES, prior.REGIMES)
        np.testing.assert_allclose(w[2], w[2, :, :, ::-1], rtol=0, atol=1e-14)
        np.testing.assert_allclose(w[2].sum((1, 3)) @ np.arange(9), 4.0)
        np.testing.assert_allclose(
            prior.law(3, prior.base.Q, prior.base.REGIMES), prior.base.law(3)
        )

    def test_no_evidence(self):
        w = prior.law(1, prior.RATES, prior.REGIMES)
        s = prior.evaluate(np.full((11, 2, 32), 0.5), np.arange(32) % 2, w)
        np.testing.assert_allclose(s[..., 0, 3], 0.1356)
        np.testing.assert_allclose(s[..., 1, 3], 0.25)
