"""Synthetic explicit refresh and order comparisons for R7893."""

import unittest

import numpy as np
import rtm_repair_memopreciselast_verify as verifier
import test_repair_memoreviseprobe_verify as prior


def _example():
    rng = np.random.default_rng(7893)
    d = {
        "trainRuns": rng.integers(2, size=(64, 3, 3)).astype(str),
        "trainKey": rng.normal(size=(1024, 3, 57)),
        "testKey": rng.normal(size=(64, 2, 2, 2, 2, 3, 57)),
    }
    d["testKey"][:4, ..., :19] = 0.0
    trimmed = {k: d[k][..., :19] for k in ("trainKey", "testKey")}
    probe = prior._policy(trimmed, {"runs": d["trainRuns"]})
    choice = probe["older"][..., [0, 0, 1, 3, 2, 0]]
    x = {
        **probe,
        "older": choice,
        "last": np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.5]),
        "rates": np.array(prior.RATES),
    }
    v = rng.integers(-1, 2, (2, 64, 2, 2, 2, 17), dtype=np.int8)
    v[..., 16] = 1 - 2 * np.arange(2)
    v[..., 15] = 1 - 2 * np.arange(2)[:, None]
    v[..., 0] = 0
    scores = np.zeros((2, 64, 5, 17, 6))
    swaps = np.zeros((64, 5, 6))
    for i, (a, b) in enumerate(prior.RATES):
        for t, j, h, k in np.ndindex(2, 2, 2, 2):
            p = 0.25 * (a if h != t else 1 - a) * (b if k != t else 1 - b)
            first = choice[:, j, h, k, i]
            # Explicit four branches, ordered by which slot is refreshed
            # and whether the reader sees the opposite time direction.
            early_swap = first * np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.5])
            recent_swap = (1 - first) * np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
            swaps[:, i] += p * (early_swap + recent_swap)
            for vote, mass in (
                (v[:, :, j, t, k], first - early_swap),
                (v[:, :, 1 - j, k, t], early_swap),
                (v[:, :, j, h, t], 1 - first - recent_swap),
                (v[:, :, 1 - j, t, h], recent_swap),
            ):
                credit = (vote == 1 - 2 * t) + 0.5 * (vote == 0)
                scores[:, :, i] += p * credit[..., None] * mass[None, :, None, :]
    groups = scores.reshape(2, 16, 4, 5, 17, 6).mean(2)
    y = {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "swapRate": swaps.reshape(16, 4, 5, 6).mean(1),
    }
    return d, {"vote": v}, x, y


class TestPreciseLast(unittest.TestCase):
    def test_all_readers(self):
        result = verifier.verify(*_example())
        groups = result["groups"]
        np.testing.assert_allclose(groups[:, :, :, 16, [0, 2, 3, 4]], 1)
        np.testing.assert_allclose(groups[:, :, :, 0], 0.5)
        np.testing.assert_allclose(groups[0, 0, 0, [15, 16], 3], [0.825, 1])
        np.testing.assert_allclose(result["swapRate"][:, :, 1], 0)
        np.testing.assert_allclose(result["swapRate"][:, :, [3, 5]], 0.5)

    def test_selector_ignores_new_features(self):
        d, z, x, y = _example()
        for key in ("trainKey", "testKey"):
            d[key][..., 19:] = 1e5
        verifier.verify(d, z, x, y)
        d["trainRuns"][:, :, 2] = d["trainRuns"][:, :, 1]
        with self.assertRaises(AssertionError):
            verifier.verify(d, z, x, y)

    def test_corruption(self):
        d, z, x, y = _example()
        for key in ("older", "last", "coef", "ability", "rates"):
            arr = x[key].copy()
            arr.flat[-1] += 0.02
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                verifier.verify(d, z, {**x, key: arr}, y)
        for key in y:
            arr = y[key].copy()
            arr.flat[-1] += 0.02
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                verifier.verify(d, z, x, {**y, key: arr})
