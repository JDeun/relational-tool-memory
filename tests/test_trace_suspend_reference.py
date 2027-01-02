"""Synthetic tests for the twelve-state suspended-memory reference."""

import unittest

import numpy as np
from rtm_trace_filter import predict
from rtm_trace_suspend_reference import reference

FIXED = [0.92, 0.025, 0.02, 0.035]


class SuspendReferenceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6059)
        self.keys = rng.integers(2, size=(5, 24, 3), dtype=np.int8)
        self.counts = rng.multinomial(8, [0.35, 0.35, 0.30], size=(5, 24))[..., :2]

    def test_aggregate_to_seven_states(self):
        p, d = reference(self.keys, self.counts, FIXED, 0.15, 1, True)
        self.assertEqual(p.shape, (5, 24, 12))
        self.assertEqual(d.shape, (5, 24))
        self.assertEqual(p.dtype, np.float64)
        self.assertEqual(d.dtype, np.float64)
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            d, predict(self.keys, self.counts)[..., 0], atol=1e-14, rtol=0
        )
        np.testing.assert_array_equal(p[:, 0, 6:], np.zeros((5, 6)))
        np.testing.assert_array_equal(p[:, 0, :6], np.full((5, 6), 1 / 6))

    def test_tempering_and_dormant_identity(self):
        # A strong observation followed by an uninformative group. At time
        # two exactly sleep*win of the first update has returned to activity.
        keys = np.zeros_like(self.keys)
        counts = np.zeros_like(self.counts)
        counts[:, 0] = [8, 0]
        params = [0.5, 0.1, 0.1, 0.3]
        win = 0.6
        beta = 0.43
        keep, kept = reference(keys, counts, params, win, beta)
        drop, dropped = reference(keys, counts, params, win, beta, True)
        grid = [np.arange(3, 13) / 100, np.arange(32, 51) / 100]
        likelihood = np.array(
            [np.mean(((1 - f) ** 8 + f**8) / 2) ** beta for f in grid]
        )
        post = np.tile(likelihood, 3)
        post /= post.sum()
        np.testing.assert_allclose(keep[0, 1, 6:], 0.3 * post)
        np.testing.assert_allclose(
            keep[0, 1, :6], 0.5 * post + 0.1 * post[np.arange(6) ^ 1] + 0.1 / 6
        )
        np.testing.assert_array_equal(keep[:, :2], drop[:, :2])
        np.testing.assert_allclose(
            keep[0, 2, :6] - drop[0, 2, :6], 0.3 * win * (post - 1 / 6)
        )
        np.testing.assert_array_equal(keep[:, 2, 6:], drop[:, 2, 6:])
        self.assertLess(kept[0, 2], dropped[0, 2])
        # Tempering acts on the likelihood only.
        expected = np.mean([np.mean(2 * f * (1 - f)) for f in grid])
        self.assertAlmostEqual(kept[0, 0], expected)

    def test_causal_history_and_direction_symmetry(self):
        p, d = reference(self.keys, self.counts, FIXED, 0.23, 1.2)
        for t in (0, 1, 16, 23):
            keys, counts = self.keys.copy(), self.counts.copy()
            keys[:, t + 1 :] = 1 - keys[:, t + 1 :]
            counts[:, t:] = [0, 8]
            a, b = reference(keys, counts, FIXED, 0.23, 1.2)
            np.testing.assert_array_equal(a[:, : t + 1], p[:, : t + 1])
            np.testing.assert_array_equal(b[:, : t + 1], d[:, : t + 1])
        a, b = reference(self.keys, self.counts[:, :, ::-1], FIXED, 0.23, 1.2)
        np.testing.assert_allclose(a, p, atol=1e-14, rtol=0)
        np.testing.assert_allclose(b, d, atol=1e-14, rtol=0)

    def test_no_evidence_and_tempered_limits(self):
        p, d = reference(self.keys, np.zeros_like(self.counts), FIXED, 0.15, 4)
        fraction = 0.0
        for t in range(24):
            np.testing.assert_allclose(p[:, t, 6:], fraction / 6, atol=1e-15)
            np.testing.assert_allclose(
                d[:, t], (1 - fraction) * d[0, 0] + fraction * 0.5
            )
            fraction = 0.035 * (1 - fraction) + 0.85 * fraction
        p, d = reference(self.keys, self.counts, FIXED, 0.15, 1e5)
        np.testing.assert_allclose(p.sum(-1), 1)
        self.assertTrue(np.isfinite(d).all())

    def test_malformed(self):
        args = [self.keys, self.counts, FIXED, 0.15, 1, False]
        for i, bad in (
            (0, self.keys - 1),
            (0, self.keys[:, :23]),
            (0, self.keys.astype(float)),
            (1, self.counts[0]),
            (1, -self.counts),
            (1, np.full_like(self.counts, 5)),
            (2, [0.4, 0.2, 0.4, 0]),
            (2, [0.2] * 4),
            (2, [np.nan] * 4),
            (2, [0.5, 0.5]),
            (3, 0),
            (3, 1),
            (3, np.nan),
            (4, 0),
            (4, -1),
            (4, np.inf),
            (5, 1),
        ):
            changed = args.copy()
            changed[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                reference(*changed)
