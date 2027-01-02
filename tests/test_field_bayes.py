"""Independent enumeration checks for exact field matching."""

import math
import unittest

import numpy as np
from field_bayes import fit, posterior


def _path(x, y, i, j, params):
    weight, rate, change = params
    w = x.shape[1]
    events = [*x[:, i], *y[:, j]]
    prior = (1 - change if i == j else change / (w - 1)) / w
    likelihood = math.prod((1 - rate if match else rate) for match in events)
    return weight * prior * likelihood, len(events) - sum(int(e) for e in events)


def _enumerate(x, y, mask, params):
    score = np.zeros(len(mask))
    for j in range(len(mask)):
        if mask[j]:
            for i in range(len(mask)):
                for p in params:
                    score[j] += _path(x, y, i, j, p)[0]
    return score / score.sum()


def _em(x, y, truth, mixed):
    params = [[0.5, 0.05, 0.18], [0.5, 0.31, 0.60]] if mixed else [[1.0, 0.15, 0.33]]
    for _ in range(24):
        total = np.zeros((len(params), 3))
        for a, b, j in zip(x, y, truth, strict=True):
            paths = [
                (k, i, *_path(a, b, i, j, p))
                for k, p in enumerate(params)
                for i in range(a.shape[1])
            ]
            norm = math.fsum(r[2] for r in paths)
            for k, i, mass, errors in paths:
                total[k] += mass / norm * np.array([1.0, errors, float(i != j)])
        for k, (count, errors, changed) in enumerate(total):
            params[k] = [
                (count + 1) / (len(x) + len(params)),
                (errors + 1) / (10 * count + 2),
                (changed + 1) / (count + 2),
            ]
    return params


class TestFieldBayes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(486801001)

    def examples(self, w):
        bits = self.rng.integers(2, size=(7, 11, w), dtype=np.uint8)
        bits[:, 10, 0] = 1
        return bits[:, :8], bits[:, 8:10], bits[:, 10].astype(bool)

    def test_full_enumeration(self):
        for w in (2, 6, 10, 18):
            x, y, mask = self.examples(w)
            for params in ([[1.0, 0.24, 0.28]], [[0.7, 0.09, 0.12], [0.3, 0.34, 0.57]]):
                p = posterior(x, y, mask, params)
                truth = [
                    _enumerate(a, b, m, params)
                    for a, b, m in zip(x, y, mask, strict=True)
                ]
                self.assertEqual(p.dtype, np.float64)
                self.assertTrue((p[~mask] == 0).all())
                np.testing.assert_allclose(p, truth, rtol=1e-13, atol=1e-15)

    def test_em_against_joint_responsibilities(self):
        x, y, _ = self.examples(6)
        truth = self.rng.integers(6, size=len(x))
        for mixed in (False, True):
            np.testing.assert_allclose(
                fit(x, y, truth, mixed), _em(x, y, truth, mixed), rtol=1e-12, atol=1e-14
            )

    def test_source_relabeling_and_observation_order(self):
        x, y, mask = self.examples(10)
        order = self.rng.permutation(10)
        j = self.rng.integers(10, size=len(x))
        params = fit(x, y, j)
        x2 = x[:, ::-1, order]
        y2 = y[:, ::-1, order]
        params2 = fit(x2, y2, np.argsort(order)[j])
        np.testing.assert_allclose(params, params2, atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            posterior(x, y, mask, params)[:, order],
            posterior(x2, y2, mask[:, order], params2),
            atol=1e-13,
            rtol=0,
        )

    def test_tiny_alternative_and_endpoints(self):
        x = np.zeros((1, 8, 3), dtype=int)
        x[:, :, 1] = 1
        y = np.ones((1, 2, 3), dtype=int)
        # The old dominant mass rounds to the total. Subtracting it would
        # erase all support for the only permitted current source.
        np.testing.assert_array_equal(
            posterior(x, y, [[0, 1, 0]], [[1, 1e-4, 1]]), [[0, 1, 0]]
        )
        np.testing.assert_array_equal(
            posterior(x, y, [[1, 1, 1]], [[1, 0, 1]]), [[0.5, 0, 0.5]]
        )
        np.testing.assert_array_equal(
            posterior(x, y, [[1, 1, 1]], [[1, 0, 0]]), [[0, 1, 0]]
        )

    def test_invalid_inputs(self):
        x, y, mask = self.examples(6)
        params = [[1, 0.1, 0.2]]
        with self.assertRaises(ValueError):
            posterior(x, y, np.zeros_like(mask), params)
        with self.assertRaises(ValueError):
            posterior(x, y, mask, [[0.4, 0.1, 0.2]])
        with self.assertRaises(ValueError):
            posterior(x[:, :, :1], y[:, :, :1], mask[:, :1], params)
        with self.assertRaises(ValueError):
            fit(x, y, np.full(len(x), -1))
        with self.assertRaises(ValueError):
            fit(x, y, np.zeros(len(x)))
