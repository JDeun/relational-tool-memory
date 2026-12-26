import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_write_trust as s

p = s.policy


class TwoWrites(unittest.TestCase):
    def test_hold_and_refresh(self):
        cols = [
            np.array(x)
            for x in (
                [0, 0, 0, 0, 1, 1],
                [0, 0, 0, 0, 2, 2],
                [6, 7, 8, 9, 7, 9],
                [6, 6, 6, 6, 7, 7],
                [8, 8, 8, 8, 6, 6],
            )
        ]
        rows, cur, first, active = p.event_rows(*cols)
        np.testing.assert_array_equal(rows[cur], [0, 0, 2, 2, 4, 4])
        np.testing.assert_array_equal(rows[first], [0, 0, 0, 0, 4, 4])
        np.testing.assert_array_equal(active, [0, 0, 1, 1, 0, 0])
        with self.assertRaises(ValueError):
            p.event_rows(*[x[1:] for x in cols])

    def test_no_future_leak(self):
        ids = np.array([0, 0, 0, 1, 2])
        rows = np.array([0, 1, 3, 4])
        cur = np.array([0, 1, 1, 2, 3])
        reps, inv = s.prefix_layout(ids, rows, cur)
        x = np.ones((3, 4, 8))
        s.check_prefix(x, reps, inv)
        x[1, 1, 2] = 2
        with self.assertRaises(ValueError):
            s.check_prefix(x, reps, inv)

    def test_moments(self):
        rng = np.random.default_rng(10)
        ids = np.arange(34) % 9
        a = rng.random((3, 34))
        p0 = rng.random(34)
        w = rng.random((2, 3, 34))
        y = rng.integers(2, size=34)
        aa, bb = s.moments(a, p0, y, w, ids)
        x = rng.normal(size=(3, 9, s.D))
        stats = np.zeros((s.D, s.D + 2))
        s.add(stats, x, aa, bb)
        raw = x[:, ids] * (p0 - a)[..., None]
        np.testing.assert_allclose(
            stats[:, -1], np.einsum("urn,rnf,rn->f", w / 4, raw, y - a), atol=1e-12
        )
        np.testing.assert_allclose(
            stats[:, :-2], np.einsum("urn,rnf,rnm->fm", w / 4, raw, raw), atol=1e-12
        )
        np.testing.assert_allclose(
            stats[:, -2],
            np.einsum("rnf,rn->f", x, aa * s.timing.best_rate(aa, bb)),
            atol=1e-12,
        )

    def test_disable(self):
        a = np.zeros((3, 4))
        z = np.ones((3, 4, 16))
        x = list(p.features(a[0], a, a[0], [z] * 4, z))
        b = np.zeros((2, 7, s.D))
        b[..., 0] = 0.1
        b[..., 7] = 0.6
        r = p.rates(x, b)
        np.testing.assert_allclose(r[:, 0], 0.1 + 0.6 * np.tanh(1))
        np.testing.assert_allclose(r[:, -1], 0.1)
        np.testing.assert_allclose(r[:, -2], 0.1)
        self.assertFalse(x[-1][..., 7:].any())
