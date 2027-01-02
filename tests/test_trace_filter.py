"""Synthetic peer streams with independent latent path enumeration."""

import unittest
from itertools import pairwise, product
from math import fsum, prod

import numpy as np
from rtm_trace_filter import predict


def transition(u, v):
    if u == 6:
        return 0.85 if v == 6 else 0.025
    if v == 6:
        return 0.035
    if v == u:
        return 0.92
    return 0.025 if u // 2 == v // 2 else 0.005


def grid(key, s, stable):
    if s == 6:
        return [0.5]
    matched = key[s // 2] == s % 2
    if stable:
        return [0.09 if matched else 0.47]
    return [x / 100 for x in (range(3, 13) if matched else range(32, 51))]


def oracle(keys, counts, t, stable):
    # Sum paths all the way to the forecast state. There is no filtering
    # recursion here. The fixed-rate diagnostic has just six constant paths.
    paths = (
        ((s,) * (t + 1) for s in range(6))
        if stable
        else product(range(7), repeat=t + 1)
    )
    y = []
    weights = []
    for path in paths:
        if path[0] == 6:
            continue
        w = 1 / 6
        if not stable:
            w *= prod(transition(a, b) for a, b in pairwise(path))
        for j, s in enumerate(path[:-1]):
            a, b = counts[j].tolist()
            rates = grid(keys[j], s, stable)
            w *= fsum(r**a * (1 - r) ** b for f in rates for r in (f, 1 - f)) / (
                2 * len(rates)
            )
        rates = grid(keys[t], path[-1], stable)
        y.append(w * fsum(f * (1 - f) * 2 for f in rates) / len(rates))
        weights.append(w)
    return fsum(y) / fsum(weights)


class TraceFilterTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6046)
        self.keys = rng.integers(2, size=(3, 24, 3), dtype=np.int8)
        self.counts = rng.multinomial(8, [0.15, 0.55, 0.30], size=(3, 24))[..., :2]
        self.counts[0, :3] = [[0, 8], [4, 4], [1, 5]]

    def test_exact_history_paths(self):
        pred = predict(self.keys, self.counts)
        self.assertEqual(pred.shape, (3, 24, 2))
        self.assertEqual(pred.dtype, np.float64)
        for stream in (0, 1):
            for arm, times in enumerate(((0, 1, 2, 3), (0, 1, 2, 3, 8, 23))):
                for t in times:
                    value = oracle(self.keys[stream], self.counts[stream], t, arm == 1)
                    self.assertAlmostEqual(pred[stream, t, arm], value, places=13)

    def test_empty_history_and_null_mass(self):
        out = predict(self.keys, np.zeros_like(self.counts))
        null = 0.0
        for t in range(24):
            expected = (1 - null) * out[0, 0, 0] + null * 0.5
            np.testing.assert_allclose(out[:, t, 0], expected, atol=1e-14, rtol=0)
            np.testing.assert_allclose(
                out[:, t, 1], 0.09 * 0.91 + 0.47 * 0.53, atol=1e-14, rtol=0
            )
            null = null * 0.85 + (1 - null) * 0.035

    def test_no_access_to_present_or_future_counts(self):
        original = predict(self.keys, self.counts)
        for t in (0, 2, 17, 23):
            keys, counts = self.keys.copy(), self.counts.copy()
            counts[:, t:] = [0, 8]
            keys[:, t + 1 :] = 1 - keys[:, t + 1 :]
            changed = predict(keys, counts)
            np.testing.assert_array_equal(original[:, : t + 1], changed[:, : t + 1])
        other = self.counts.copy()
        other[0, 0] = [4, 4]
        fresh = predict(self.keys, other)
        np.testing.assert_array_equal(fresh[1:], original[1:])
        self.assertGreater(np.max(abs(fresh[0] - original[0])), 1e-5)

    def test_flag_relabeling_and_per_group_orientation(self):
        original = predict(self.keys, self.counts)
        keys = (self.keys[:, :, [1, 2, 0]] ^ [1, 0, 1]).astype(bool)
        c = self.counts.copy()
        c[:, 1::2] = self.counts[:, 1::2, ::-1]
        np.testing.assert_allclose(predict(keys, c), original, atol=1e-14, rtol=0)

    def test_bad_inputs(self):
        k, c = self.keys, self.counts
        for bad in (k[:, :20], k.astype(float), k - 1, k + 1, k[0]):
            with self.assertRaises(ValueError):
                predict(bad, c)
        for bad in (
            c[0],
            c[:1],
            c.astype(float),
            c.astype(bool),
            -c,
            np.full_like(c, 5),
            np.full_like(c, 255, dtype=np.uint8),
        ):
            with self.assertRaises(ValueError):
                predict(k, bad)
