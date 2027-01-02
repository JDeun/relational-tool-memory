"""Synthetic tests for state swaps, timing and accounting."""

import unittest

import numpy as np
import rtm_trust_parts_score as study

t = study.trial


class Parts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1261)

        def joint():
            m = rng.uniform(size=(4, 8, 4, 2))
            return m / m.sum(axis=(2, 3), keepdims=True)

        self.a, self.b = joint(), joint()
        self.b[:, :2] = self.a[:, :2]
        self.steps = np.full(4, 2)

    def test_swaps(self):
        v = t.split(self.a, self.b, self.steps)
        old, x = t.joint(self.a)
        new, y = t.joint(self.b)
        for name, w, p in (("state", new, x), ("within", old, y)):
            mass, cond = t.joint(v[name])
            np.testing.assert_allclose(mass, w)
            np.testing.assert_allclose(cond, p)
        for name in ("state_back", "within_back", "both_back"):
            np.testing.assert_array_equal(v[name][:, :3], self.b[:, :3])
        z = new[:, 3:, 3:4]
        np.testing.assert_allclose(
            v["both_back"][:, 3:], self.a[:, 3:] * z + self.b[:, 3:] * (1 - z)
        )
        self.b[:, 6:] = self.a[:, 6:]
        for name, w in t.split(self.a, self.b, self.steps).items():
            np.testing.assert_array_equal(w[:, :6], v[name][:, :6])

    def test_common(self):
        self.assertEqual(t.common(11, [7, 7], [0, 1]), 7)
        self.assertEqual(t.common(11, [7, 7], [0, 0]), 11)
        self.assertEqual(t.common(11, [12, 17], [1, 0]), 11)
        with self.assertRaises(AssertionError):
            t.common(11, [6, 8], [1, 0])

    def test_reject(self):
        self.b[0, 2, 0] += self.b[0, 2, 1]
        self.b[0, 2, 1] = 0
        with self.assertRaises(AssertionError):
            t.split(self.a, self.b, self.steps)
        with self.assertRaises(AssertionError):
            t.split(self.a, self.b, self.steps + 2)

    def test_attribution(self):
        base = t.pack(self.a)[..., 0] ** 2
        state = t.split(self.a, self.b, self.steps)["state"]
        v = t.split(self.a, state, self.steps)
        delta = base - t.pack(state)[..., 0] ** 2
        parts = study.decompose(
            base - t.pack(v["state"])[..., 0] ** 2,
            base - t.pack(v["within"])[..., 0] ** 2,
            delta,
        )
        np.testing.assert_allclose(parts[..., 0], delta, atol=1e-14)
        np.testing.assert_allclose(parts[..., 1], 0.0, atol=1e-14)

    def test_paired(self):
        state = np.tile(np.arange(128)[:, None], (1, 64))
        mask = state < 2
        effects = np.stack([state, -state, state * 0], -1)
        row = study.summarize(effects, mask, study.bootstrap())
        self.assertEqual(row["pairs"], 1)
        self.assertGreater(row["empty"], 0)
        self.assertEqual(row["bounds"][0], [0.5, 0.5])
