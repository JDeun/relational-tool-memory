"""Synthetic checks of shared random draws, scope-specific errors and routing."""

import unittest

import numpy as np
from rtm_repair_memoauditscope_replay import replay


class AuditScopeReplayTest(unittest.TestCase):
    def test_registered_draws(self):
        # Vectorized cumulative walks, independent of the replay's recurrences.
        rng = np.random.default_rng(820001)
        start = rng.integers(3, size=(32, 1))
        u = rng.random((32, 31))
        moves = (u < 0.1).astype(int) + (u < 0.05)
        state = np.cumsum(np.hstack((start, moves)), axis=1) % 3
        first = rng.integers(2, size=(32, 1))
        toggles = rng.random((32, 31)) < 0.0625
        reverse = np.cumsum(np.hstack((first, toggles)), axis=1) % 2 == 1
        q = np.array([0.9, 0.5, 0.1])[state]
        audit = rng.random((32, 32))
        reports = rng.random((32, 32, 8))
        order = np.concatenate([rng.permutation(128) for _ in range(64)])
        for shift in (0, 1):
            h = replay(shift)
            b = np.where(reverse, 1 - q, q) if shift else q
            expected = {
                "state": state,
                "inversion": reverse & bool(shift),
                "outside": audit < q,
                "inside": audit < b,
                "error": (reports >= b[..., None]).flatten(),
                "order": order,
            }
            self.assertEqual(set(h), set(expected) | {"gate"})
            for key, value in expected.items():
                np.testing.assert_array_equal(h[key], value, strict=True)

    def test_shared_draws_except_for_target_scope(self):
        clean, changed = replay(0), replay(1)
        for name in ("state", "outside", "order"):
            np.testing.assert_array_equal(clean[name], changed[name])
        np.testing.assert_array_equal(clean["inside"], clean["outside"])
        np.testing.assert_array_equal(clean["gate"][..., 0], clean["gate"][..., 1])
        np.testing.assert_array_equal(clean["gate"][..., 1], changed["gate"][..., 1])
        unchanged = ~changed["inversion"] | (changed["state"] == 1)
        np.testing.assert_array_equal(
            clean["inside"][unchanged], changed["inside"][unchanged]
        )
        mask = np.repeat(unchanged, 8)
        np.testing.assert_array_equal(clean["error"][mask], changed["error"][mask])
        self.assertTrue(np.any(clean["error"] != changed["error"]))
        self.assertTrue(np.any(changed["gate"][..., 0] != changed["gate"][..., 1]))

    def test_strategy_order_and_window(self):
        h = replay(1)
        gate = h["gate"]
        self.assertEqual(gate.shape, (32, 32, 5))
        self.assertEqual(gate.dtype, np.int64)
        for k, source in enumerate(("inside", "outside")):
            # With a uniform prior a single success gives 0.7133 and a
            # single failure gives 0.2867, just beyond both thresholds.
            np.testing.assert_array_equal(
                gate[:, 0, k], np.where(h[source][:, 0], 1, 2)
            )
        np.testing.assert_array_equal(gate[..., 2], 0)
        np.testing.assert_array_equal(gate[..., 3], 1)
        for t in range(32):
            rate = h["inside"][:, max(0, t - 3) : t + 1].mean(axis=1)
            np.testing.assert_array_equal(
                gate[:, t, 4], np.select([rate >= 0.7, rate <= 0.3], [1, 2])
            )

    def test_unknown_environment(self):
        for bad in (-1, 2, 0.5, "1"):
            with self.assertRaises(ValueError):
                replay(bad)
