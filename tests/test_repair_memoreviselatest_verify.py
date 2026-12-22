"""Synthetic direct replay of each presentation choice for R7878."""

import unittest

import numpy as np
import rtm_repair_memoreviselatest_verify as verifier

RATES = ((0.25, 0.10), (0.10, 0.25), (0.45, 0.05), (0.05, 0.45), (0.2, 0.2))


def _example():
    rng = np.random.default_rng(7878)
    v = rng.integers(-1, 2, (2, 64, 2, 2, 2, 15), dtype=np.int8)
    v[..., 5] = 1 - 2 * np.arange(2)
    v[..., 0] = 1 - 2 * np.arange(2)[:, None]
    v[..., 3] = 0
    old = rng.random((64, 2, 2, 2, 5, 7))
    old[..., 3] = 0.5
    old[:4, ..., 0] = 1.0
    old[4:8, ..., 0] = 0.0
    choice = np.stack([old[..., k] for k in (0, 0, 1, 3, 2, 0)], axis=-1)
    x = {"older": choice, "last": np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.5])}
    scores = np.zeros((2, 64, 5, 15, 6))
    swaps = np.zeros((64, 5, 6))
    for i, (a, b) in enumerate(RATES):
        for t, j, h, k, slot in np.ndindex(2, 2, 2, 2, 2):
            p = 0.25 * (a if h != t else 1 - a) * (b if k != t else 1 - b)
            select = choice[:, j, h, k, i]
            p = p * (select if slot == 0 else 1 - select)
            obs = [h, k]
            obs[slot] = t
            q = (
                np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.5])
                if slot == 0
                else np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
            )
            swaps[:, i] += p * q
            for flip in range(2):
                first, last = obs[::-1] if flip else obs
                vote = v[:, :, j ^ flip, first, last]
                hit = (vote == 1 - 2 * t) + 0.5 * (vote == 0)
                scores[:, :, i] += (
                    hit[..., None] * (p * (q if flip else 1 - q))[None, :, None, :]
                )
    groups = scores.reshape(2, 16, 4, 5, 15, 6).mean(2)
    y = {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "swapRate": swaps.reshape(16, 4, 5, 6).mean(1),
    }
    return {"vote": v}, {"older": old}, x, y


class TestReviseLatest(unittest.TestCase):
    def test_order_and_refresh(self):
        y = verifier.verify(*_example())
        rate = y["swapRate"]
        np.testing.assert_allclose(rate[:, :, 1], 0)
        np.testing.assert_allclose(rate[:, :, [3, 5]], 0.5)
        np.testing.assert_allclose(rate[:2, 0, 0], [1, 0])
        np.testing.assert_allclose(y["groups"][:, :, :, 5, [0, 2, 3, 4]], 1)
        np.testing.assert_allclose(y["groups"][0, 0, 0, 5, [0, 1, 5]], [1, 0.9, 0.95])
        np.testing.assert_allclose(y["groups"][1, 1, 0, 5, [0, 1, 5]], [1, 1, 0.875])
        np.testing.assert_allclose(y["groups"][:, :, :, 3], 0.5)

    def test_corruption(self):
        z, probe, x, y = _example()
        x["last"][1] = 1.0
        with self.assertRaisesRegex(AssertionError, "last"):
            verifier.verify(z, probe, x, y)
        x["last"][1] = 0.0
        y["swapRate"][1, 2, 1] = 1.0
        with self.assertRaisesRegex(AssertionError, "swapRate"):
            verifier.verify(z, probe, x, y)
        probe["older"][0, 0, 0, 1, 2, 1] = -0.125
        with self.assertRaisesRegex(ValueError, "selection"):
            verifier.verify(z, probe, x, y)
