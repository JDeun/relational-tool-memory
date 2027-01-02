"""Small independent algebra checks; no benchmark data or model dependencies."""

import unittest
from itertools import combinations

import numpy as np
from rtm_qos_direct import choose, predict


def synthetic():
    h = np.random.default_rng(27).normal(size=(5, 12, 12))
    h[:, 0, 1] = np.nan
    h[0, 3:5, 8] = np.nan
    return h


class DirectTests(unittest.TestCase):
    def test_design_against_conditional_covariance(self):
        h = synthetic()
        actual = choose(h)
        for row, picked in zip(h, actual, strict=True):
            filled = np.where(np.isnan(row), np.nanmean(row, axis=0), row)
            targets = np.column_stack(
                (filled[:, 0] - filled[:, 1], filled[:, 2] - filled[:, 3])
            )
            joined = np.column_stack((targets, filled[:, 4:]))
            cov = np.cov(joined, rowvar=False, bias=True)

            def score(pair, cov=cov):
                idx = np.asarray(pair) + 2
                p = cov[np.ix_(idx, idx)]
                c = cov[:2, idx]
                reduction = c @ np.linalg.inv(p + 0.25 * np.diag(np.diag(p))) @ c.T
                return (np.diag(reduction) / np.diag(cov[:2, :2])).sum()

            best = max(combinations(range(8), 2), key=score)
            self.assertEqual(picked.tolist(), list(best))

    def test_factor_and_ridge(self):
        h = synthetic()
        pairs = np.array([[3, 4], [1, 2], [6, 2], [5, 4], [3, 7]])
        obs = np.array(
            [[1.0, -2.0], [np.nan, 0.1], [0.1, np.nan], [2.0, 1.0], [np.nan, np.nan]]
        )
        result = predict(h, pairs, obs)
        self.assertEqual(
            set(result), {"last", "median", "recent", "neighbor", "factor", "ridge"}
        )
        for i, row in enumerate(h):
            avg = np.nanmean(row, axis=0)
            x = np.nan_to_num(row - avg)
            sigma = x.std(axis=0)
            ok = np.isfinite(obs[i])
            cols = 4 + pairs[i, ok]
            residual = obs[i, ok] - avg[cols]
            # Compute ridge without standardizing the columns.
            cov = x.T @ x / 12
            cc = cov[np.ix_(cols, cols)] + 0.25 * np.diag(sigma[cols] ** 2)
            linear = avg[:4] + cov[:4, cols] @ np.linalg.solve(cc, residual)
            np.testing.assert_allclose(result["ridge"][i], linear, atol=1e-12)
            # Independent primal latent-factor solve using spectral decomposition.
            eig, vec = np.linalg.eigh((x / sigma).T @ (x / sigma) / 12)
            L = vec[:, -3:] * np.sqrt(eig[-3:])
            U = L[cols]
            latent = np.linalg.solve(
                U.T @ U + 0.25 * np.eye(3), U.T @ (residual / sigma[cols])
            )
            factors = avg[:4] + sigma[:4] * (L[:4] @ latent)
            np.testing.assert_allclose(result["factor"][i], factors, atol=1e-12)

    def test_constant_columns_and_recent_fallback(self):
        h = np.full((2, 12, 12), 0.75)
        h[0, :, 0] = np.arange(12)
        h[0, 9:, 0] = np.nan
        h[1, :, 0] = np.arange(12)
        h[1, 10, 0] = np.nan
        np.testing.assert_equal(choose(h), [[0, 1], [0, 1]])
        out = predict(h, choose(h), [[999, 555], [np.nan, np.nan]])
        np.testing.assert_equal(out["recent"][:, 0], [4, 10])
        np.testing.assert_equal(out["last"][:, 0], [8, 11])
        for k in ("ridge", "factor", "neighbor"):
            np.testing.assert_allclose(out[k], np.nanmean(h[:, :, :4], axis=1))

    def test_signed_neighbor_and_order(self):
        h = synthetic()
        h[:, :, 5] = -h[:, :, 0] * 2
        idx = np.tile([1, 2], (len(h), 1))
        obs = np.tile([3.0, -1.0], (len(h), 1))
        expected = h[:, :, 0].mean(axis=1)
        a = predict(h, idx, obs)
        b = predict(h, idx[:, ::-1], obs[:, ::-1])
        np.testing.assert_allclose(
            a["neighbor"][:, 0], expected - (3.0 + 2 * expected) / 2.5
        )
        for k in a:
            np.testing.assert_equal(a[k], b[k])

    def test_no_cross_batch_leak(self):
        h = synthetic()
        h2 = h.copy()
        h2[1:] *= -1234
        obs = np.zeros((len(h), 2))
        idx = choose(h)
        np.testing.assert_equal(idx[0], choose(h2)[0])
        a = predict(h, idx, obs)
        b = predict(h2, choose(h2), obs)
        for k in a:
            np.testing.assert_allclose(a[k][0], b[k][0])

    def test_reject_bad_input(self):
        h = synthetic()[:1]
        for idx in ([[1, 1]], [[2, 8]], [[0, -1]], [[0.5, 1.0]]):
            with self.assertRaises(ValueError):
                predict(h, idx, [[1, 1]])
        with self.assertRaises(ValueError):
            predict(h, [[0, 1]], [[1, 2, 3]])
        h[0, 0:4, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(h)
