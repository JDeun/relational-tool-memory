"""Checks against direct path reweighting and shifted evidence."""

import unittest

import numpy as np
import rtm_age_transport as test


class Transfer(unittest.TestCase):
    def test_recompute(self):
        rng = np.random.default_rng(1144)
        prior = rng.dirichlet(np.ones(8), size=(3, 12)).reshape(3, 12, 4, 2)
        like = rng.lognormal(size=prior.shape)

        def normalize(x):
            return x / x.sum((-1, -2), keepdims=True)

        x = np.stack((prior, normalize(prior * like)), -3).reshape(3, 12, 16) / 2
        low = test.transport(x, 0.4)
        p = prior * 0.4
        p[..., 0, :] += 0.6 * normalize(prior[..., :1, :])[..., 0, :]
        q = normalize(p * like)
        np.testing.assert_allclose(
            low, np.stack((p, q), -3).reshape(x.shape) / 2, atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            test.transport(low, 0.25), test.transport(x, 0.1), atol=1e-13, rtol=0
        )
        np.testing.assert_allclose(
            test.prior.log_change(x), test.prior.log_change(low), atol=1e-12, rtol=0
        )
        s = rng.normal(size=(3, 12))
        like[..., 1:, :] *= np.exp(s)[..., None, None]
        post = low.reshape(3, 12, 2, 4, 2)[..., 1, :, :] * 2
        post[..., 1:, :] *= np.exp(s)[..., None, None]
        np.testing.assert_allclose(
            normalize(post), normalize(p * like), atol=1e-13, rtol=0
        )

    def test_initial(self):
        x = np.zeros((2, 2, 4, 2))
        x[:, :, 0] = 0.25
        rows = x.reshape(2, 16)
        np.testing.assert_array_equal(test.transport(rows, 0.2), rows)
        for v in (0, 1, np.nan):
            with self.assertRaises(AssertionError):
                test.transport(rows, v)
        with self.assertRaises(AssertionError):
            test.transport(rows * 0.5, 0.2)
