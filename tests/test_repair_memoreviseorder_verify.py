"""Synthetic checks for R7866."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memoreviseorder_verify as verifier

RATES = ((0.25, 0.10), (0.10, 0.25), (0.45, 0.05), (0.05, 0.45), (0.2, 0.2))


def _reverse_prob(a, b, n):
    def law(p):
        return [comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]

    joint = np.outer(law(a), law(b))
    return np.triu(joint, 1).sum() + 0.5 * np.trace(joint)


def _example():
    v = np.random.default_rng(7866).integers(-1, 2, (2, 64, 2, 2, 2, 15), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)[:, None]
    v[..., 1] = 1 - 2 * np.arange(2)
    v[..., 2] = 0
    reverse = np.empty((5, 8))
    scores = np.zeros((2, 64, 5, 15, 8))
    for i, (a, b) in enumerate(RATES):
        r = _reverse_prob(a, b, 12)
        reverse[i] = (
            r,
            0,
            1,
            0.5,
            1 - r,
            float(a < b) + 0.5 * (a == b),
            _reverse_prob(a, b, 4),
            _reverse_prob(a, b, 48),
        )
        for t, j, old_err, new_err in np.ndindex(2, 2, 2, 2):
            mass = 0.25 * (a if old_err else 1 - a) * (b if new_err else 1 - b)
            h, k = t ^ old_err, t ^ new_err
            for vote, pr in (
                (v[:, :, j, h, k], 1 - reverse[i]),
                (v[:, :, 1 - j, k, h], reverse[i]),
            ):
                accuracy = (vote == 1 - 2 * t) + 0.5 * (vote == 0)
                scores[:, :, i] += mass * accuracy[..., None] * pr
    groups = scores.reshape(2, 16, 4, 5, 15, 8).mean(2)
    return (
        {"vote": v},
        {"reverse": reverse},
        {"groups": groups, "summary": groups.mean((1, 2))},
    )


class TestReviseOrder(unittest.TestCase):
    def test_replay(self):
        z, x, y = _example()
        groups = verifier.verify(z, x, y)["groups"]
        np.testing.assert_allclose(groups[0, 0, 0, 0, 1:4], [0.75, 0.90, 0.825])
        np.testing.assert_allclose(groups[1, 1, 1, 1, 1:4], [0.75, 0.90, 0.825])
        np.testing.assert_allclose(groups[:, :, :, 2], 0.5)
        np.testing.assert_allclose(np.ptp(groups[:, :, 4], axis=-1), 0, atol=1e-14)

    def test_corruption(self):
        z, x, y = _example()
        x["reverse"][2, 7] = 0.5
        with self.assertRaisesRegex(AssertionError, "reverse"):
            verifier.verify(z, x, y)
        z, x, y = _example()
        y["groups"][1, 1, 1, 8, 3] += 0.01
        with self.assertRaisesRegex(AssertionError, "groups"):
            verifier.verify(z, x, y)
