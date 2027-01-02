"""Synthetic checks for the delayed audit probability reconstruction."""

import itertools
import unittest

import numpy as np
from rtm_repair_memodaylag_math import track


def _likelihood(k, damaged, state):
    high = 0.45**k * 0.55 ** (16 - k)
    low = 0.05**k * 0.95 ** (16 - k)
    p = (high * (0.05 if state else 0.45) + low * (0.45 if state else 0.05)) / (
        high + low
    )
    return p if damaged else 1 - p


def _enumerate(count, damaged, audit, t, fixed=False):
    mass = [0.0, 0.0]
    paths = (
        ((s,) * (t + 1) for s in (0, 1))
        if fixed
        else itertools.product((0, 1), repeat=t + 1)
    )
    for path in paths:
        weight = 0.02 if path[0] else 0.98
        if not fixed:
            for i in range(t):
                weight *= 0.96 if path[i] == path[i + 1] else 0.04
        for j in range(max(0, t - 9) if fixed else 0, t - 1):
            slot = audit[j]
            weight *= _likelihood(count[j, slot], damaged[j, slot], path[j])
        mass[path[-1]] += weight
    return mass[1] / sum(mass)


class LagMathTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.count = rng.integers(17, size=(2, 128, 64, 8), dtype=np.int64)
        self.damaged = rng.random(self.count.shape) < 0.3
        self.audit = rng.integers(8, size=(128, 64), dtype=np.int64)

    def test_state_paths_and_fixed_window(self):
        posterior, window = track(self.count, self.damaged, self.audit)
        for result in (posterior, window):
            self.assertEqual(result.shape, (2, 128, 64))
            self.assertEqual(result.dtype, np.float64)
            self.assertTrue(np.all((result > 0) & (result < 1)))
        np.testing.assert_allclose(posterior[..., 0], 0.02)
        np.testing.assert_allclose(posterior[..., 1], 0.0584)
        np.testing.assert_allclose(window[..., :2], 0.02)
        for e, i in ((0, 1), (1, 127)):
            stream = self.count[e, i], self.damaged[e, i], self.audit[i]
            for t in range(8):
                self.assertAlmostEqual(posterior[e, i, t], _enumerate(*stream, t))
            for t in range(64):
                self.assertAlmostEqual(
                    window[e, i, t], _enumerate(*stream, t, fixed=True)
                )

    def test_release_time_and_expiry(self):
        a, b = track(self.count, self.damaged, self.audit)
        self.damaged[..., 12, :] ^= True
        c, d = track(self.count, self.damaged, self.audit)
        for before, after in ((a, c), (b, d)):
            np.testing.assert_array_equal(before[..., :14], after[..., :14])
            self.assertTrue(np.all(before[..., 14] != after[..., 14]))
        np.testing.assert_array_equal(b[..., 22:], d[..., 22:])

    def test_unavailable_and_unselected(self):
        original = track(self.count, self.damaged, self.audit)
        hidden = np.arange(8) != self.audit[..., None]
        hidden[:, -2:] = True
        self.count[:, hidden] = 16 - self.count[:, hidden]
        self.damaged[:, hidden] ^= True
        np.testing.assert_array_equal(
            original, track(self.count, self.damaged, self.audit)
        )

    def test_bad_inputs(self):
        for bad in (
            self.count.astype(np.float64),
            self.count[0],
            self.count + 1,
            self.count - 1,
        ):
            with self.assertRaisesRegex(ValueError, "count"):
                track(bad, self.damaged, self.audit)
        with self.assertRaisesRegex(ValueError, "damaged"):
            track(self.count, self.count, self.audit)
        for bad in (
            self.audit.T,
            self.audit.astype(np.int32),
            self.audit + 1,
            self.audit - 1,
        ):
            with self.assertRaisesRegex(ValueError, "audit"):
                track(self.count, self.damaged, bad)
