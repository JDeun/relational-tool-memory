"""Synthetic logistic tests with a separate Newton fit and scalar probabilities."""

import unittest

import numpy as np
from rtm_repair_memodaymixgain_certificate import apply, check


def synthetic():
    rng = np.random.default_rng(9598)
    features = rng.normal(size=(2, 5, 64, 4, 5))
    features[0, :, 1::2] += 1.5
    features[1, :, ::2] *= 2.5
    features[..., 3] *= 1e-12
    features[..., 4] = 3.25
    y = (features[0, ..., 0] - features[1, ..., 1] + rng.normal(size=(5, 64, 4))) > 0.3
    params = {k: np.empty((2, 2, 5)) for k in ("loc", "sd", "w")}
    params["bias"] = np.empty((2, 2))
    for m, k in np.ndindex(2, 2):
        x = features[m, :, k::2].reshape(-1, 5)
        target = y[:, k::2].ravel().astype(float)
        mu, sigma = x.mean(0), x.std(0)
        sigma[sigma < 1e-9] = 1
        a = np.column_stack((np.ones(len(x)), (x - mu) / sigma))
        beta = np.zeros(6)
        penalty = np.diag([0.0, 10.0, 10.0, 10.0, 10.0, 10.0])
        for _ in range(12):
            q = 1 / (1 + np.exp(-(a @ beta)))
            g = a.T @ (q - target) + penalty @ beta
            h = (a.T * (q * (1 - q))) @ a + penalty
            beta -= np.linalg.solve(h, g)
        params["loc"][m, k] = mu
        params["sd"][m, k] = sigma
        params["w"][m, k] = beta[1:]
        params["bias"][m, k] = beta[0]
    return features, y, params


class LogisticCertificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.p = synthetic()

    def test_fit_and_decisions(self):
        err = check(self.x, self.y, self.p)
        self.assertEqual(err.shape, (2, 2))
        self.assertEqual(err.dtype, np.float64)
        self.assertLess(err.max(), 1e-8)
        prob = apply(self.x[:, 2], self.p)
        self.assertEqual(prob.shape, (2, 16, 16))
        self.assertEqual(prob.dtype, np.float64)
        z = np.empty((2, 64, 4))
        for m, k in np.ndindex(2, 2):
            slope = self.p["w"][m, k] / self.p["sd"][m, k]
            offset = self.p["bias"][m, k] - self.p["loc"][m, k] @ slope
            z[m, k::2] = self.x[m, 2, k::2] @ slope + offset
        z = z.reshape(prob.shape)
        np.testing.assert_allclose(prob, 1 / (1 + np.exp(-z)), rtol=0, atol=1e-13)
        np.testing.assert_array_equal(prob > 0.5, z > 0)

    def test_corrupt_parameters(self):
        for key in self.p:
            altered = self.p[key].copy()
            altered[1, 1] += 1e-4
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(self.x, self.y, self.p | {key: altered})

    def test_saturated_logits(self):
        params = self.p | {
            "bias": np.array([[1000.0, -1000.0], [0.0, 0.0]]),
            "w": np.zeros((2, 2, 5)),
        }
        with np.errstate(over="raise"):
            p = apply(self.x[:, 0], params).reshape(2, 64, 4)
        np.testing.assert_array_equal(p[0, ::2], 1.0)
        np.testing.assert_array_equal(p[0, 1::2], 0.0)
        np.testing.assert_array_equal(p[1], 0.5)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            check(self.x, self.y.astype(int), self.p)
        with self.assertRaises(ValueError):
            apply(self.x[:, 0].astype(np.float32), self.p)
        with self.assertRaises(ValueError):
            apply(self.x[:, 0], self.p | {"sd": self.p["sd"] * 0})
        x = self.x[:, 0].copy()
        x[1, -1, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            apply(x, self.p)
