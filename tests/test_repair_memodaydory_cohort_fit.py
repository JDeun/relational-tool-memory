"""Small primal and policy checks using synthetic endpoints only."""

import unittest

import numpy as np
from rtm_repair_memodaydory_cohort_fit import fit, read


def _sample():
    rng = np.random.default_rng(986223)
    h = rng.normal(size=(7, 8, 5)).astype(np.float32)
    h[0, 0] = 0
    h[-1, 6:] = 0
    return h, rng.random(h.shape[:2]) < 0.5


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm == 0, 1, norm)


def _features(h):
    z = _unit(h.astype(float))
    x, y = z[:, ::2], z[:, 1::2]
    return {
        "individual": z,
        "relation": np.concatenate((abs(x - y), x * y), axis=-1),
        "common": _unit(x + y),
        "difference": _unit(x - y),
    }


class CohortFitTest(unittest.TestCase):
    def test_four_heads_against_primal_ridge(self):
        h, y = _sample()
        saved = h.copy(), y.copy()
        train, test = _features(h[:-1]), _features(h[-1:])
        first = y[:-1, ::2]
        same = first == y[:-1, 1::2]
        targets = {
            "individual": y[:-1],
            "relation": same,
            "common": first[same],
            "difference": first[~same],
        }
        train["common"] = train["common"][same]
        train["difference"] = train["difference"][~same]
        weights = fit(h[:-1], y[:-1])
        scores = read(h[-1:], weights)
        self.assertEqual(set(weights), set(targets))
        self.assertEqual(set(scores), {*targets, "pair"})
        for name, features in train.items():
            d = features.shape[-1]
            a = features.reshape(-1, d)
            rhs = a.T @ (2.0 * targets[name].ravel() - 1)
            w = np.linalg.solve(a.T @ a + np.eye(d), rhs)
            for value, expected in ((weights[name], w), (scores[name], test[name] @ w)):
                self.assertEqual(value.shape, expected.shape)
                self.assertEqual(value.dtype, np.float64)
                np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(scores["pair"].shape, (1, 8))
        self.assertEqual(scores["pair"].dtype, np.bool_)
        np.testing.assert_array_equal(h, saved[0])
        np.testing.assert_array_equal(y, saved[1])

    def test_swapping_endpoints_preserves_weights_and_swaps_answers(self):
        h, y = _sample()
        swap = np.arange(8) ^ 1
        w = fit(h, y)
        v = fit(h[:, swap], y[:, swap])
        for key in w:
            np.testing.assert_allclose(w[key], v[key], rtol=1e-12, atol=1e-12)
        old, new = read(h, w), read(h[:, swap], w)
        for key in ("relation", "common"):
            np.testing.assert_allclose(old[key], new[key], atol=1e-12)
        np.testing.assert_allclose(old["difference"], -new["difference"], atol=1e-12)
        for key in ("pair", "individual"):
            np.testing.assert_array_equal(old[key][:, swap], new[key])

    def test_routing_and_zero_fallback(self):
        h = np.tile(np.eye(2, dtype=np.float32), (1, 4, 1))
        for r, c, d, expected in (
            (1, 1, -1, [True, True]),
            (1, -1, 0, [False, False]),
            (-1, 0, -1, [False, True]),
            (0, 1, -1, [True, False]),
            (1, 0, -1, [True, False]),
            (-1, 1, 0, [True, False]),
        ):
            with self.subTest(relation=r, common=c, difference=d):
                weights = {
                    "individual": np.array([1.0, -1.0]),
                    "relation": np.array([r, 0.0, 0.0, 0.0]),
                    "common": np.array([c, 0.0]),
                    "difference": np.array([d, 0.0]),
                }
                np.testing.assert_array_equal(read(h, weights)["pair"], [expected * 4])
                self.assertFalse(read(h * 0, weights)["pair"].any())

    def test_nonfinite_state_rejected(self):
        h, y = _sample()
        weights = fit(h, y)
        for invalid in (np.nan, np.inf, -np.inf):
            h[1, 3, 2] = invalid
            with self.assertRaises(ValueError):
                fit(h, y)
            with self.assertRaises(ValueError):
                read(h, weights)
