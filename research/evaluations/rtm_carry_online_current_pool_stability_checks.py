"""Checks for conservative trust and history-level exclusions."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_stability_score as run


class Stability(unittest.TestCase):
    def test_exclusions(self):
        held = run.stable.exclusions()
        np.testing.assert_array_equal(
            held, np.random.default_rng(255501).permutation(128).reshape(8, 16)
        )
        key = np.arange(128 * 2 * 3 * 2).reshape(128, 2, 3, 2) % 80
        delta = np.ones_like(key)
        for ids in held:
            slots = run.stable.selectors(key, delta, ids)
            seen = np.concatenate([idx[0] for idx in slots])
            expected = np.full(128, 12)
            expected[ids] = 0
            np.testing.assert_array_equal(np.bincount(seen, minlength=128), expected)

    def test_unanimity(self):
        b = np.array([0.25, 0.75, 0.50, 0.50, 0.50, 0.0, 1.0])
        rows = np.tile([0.75, 0.25, 0.25, 0.75, 0.5, 0.0, 1.0], (8, 1))
        rows[-1] = [0.50, 0.50, 0.75, 0.50, 0.5, 0.75, 0.25]
        p, m, t = run.combine(b, rows)
        np.testing.assert_array_equal(p, [0.5, 0.5, 0.5, 0.5, 0.5, 0, 1])
        np.testing.assert_array_equal(m, [0, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(t, [0, 0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(run.combine(1 - b, 1 - rows)[0], 1 - p)

    def test_hidden_before_receipt(self):
        base = np.full((2, 5), 0.5)
        active = np.broadcast_to(np.arange(5) >= 3, base.shape)
        rates = np.full((8, 2, 5), 0.75)
        rates[-1, 1] = 0.25
        q, mixed, tie = run.combine(base, run.visible_rates(active, base, rates))
        np.testing.assert_array_equal(q[~active], base[~active])
        np.testing.assert_array_equal(mixed[~active], False)
        np.testing.assert_array_equal(tie[~active], True)
        np.testing.assert_array_equal(q[0, 3:], 0.75)
        np.testing.assert_array_equal(q[1, 3:], 0.5)
        np.testing.assert_array_equal(mixed[1, 3:], True)

    def test_random(self):
        rng = np.random.default_rng(255502)
        b = rng.random(512)
        r = np.clip(b + rng.normal(0.2, 0.3, (8, len(b))), 0, 1)
        p, m, t = run.combine(b, r)
        for i, col in enumerate(r.T):
            delta = col - b[i]
            self.assertEqual(
                p[i],
                col[np.argmin(abs(delta))]
                if (delta > 0).all() or (delta < 0).all()
                else b[i],
            )
        np.testing.assert_array_equal(p, run.combine(b, r[::-1])[0])
        np.testing.assert_array_equal(m | t, p == b)

    def test_clipping_before_consensus(self):
        key = np.array([[0, 0, 0]])
        z = np.array([[2.0]])
        low = {"centers": [[0]], "coef": [[1.0]]}
        zero = {"centers": [[2.0]], "coef": [[1.0]]}
        baseline = np.array([0.1])
        r = run.rates(key, baseline, z, [low] * 7 + [zero])
        np.testing.assert_array_equal(r[:7], 1.0)
        np.testing.assert_array_equal(run.combine(baseline[key], r)[0], baseline[key])


if __name__ == "__main__":
    unittest.main()
