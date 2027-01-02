"""Check the exact threshold search and tied prefixes against enumeration."""

import itertools
import unittest

import numpy as np
import rtm_trust_stopping as test


class Stopping(unittest.TestCase):
    def test_threshold_ties(self):
        rng = np.random.default_rng(1256)
        for _ in range(10):
            scores = rng.integers(0, 9, (12, 4)) / 10
            gains = rng.normal(size=scores.shape)
            out = test.scan(scores, gains)
            for t in np.r_[np.arange(11) / 10, np.arange(10) / 10 + 0.05]:
                index = np.searchsorted(out["thresholds"], t)
                direct = np.mean(
                    [
                        row[next((j for j, s in enumerate(key) if s >= t), 3)]
                        for row, key in zip(gains, scores, strict=True)
                    ]
                )
                self.assertAlmostEqual(out["means"][index], direct)

    def test_common(self):
        rng = np.random.default_rng(1255)
        for i in range(5):
            values = rng.normal(size=(2, 3, 4))
            options = list(itertools.product(range(3), range(4)))
            optimal = max(
                (values[0, a, x] + values[1, b, y]) / 2
                for (a, x), (b, y) in itertools.product(options, repeat=2)
                if (x >= i and y >= i) or (a, x) == (b, y)
            )
            self.assertAlmostEqual(test.coupled(values, i), optimal)
