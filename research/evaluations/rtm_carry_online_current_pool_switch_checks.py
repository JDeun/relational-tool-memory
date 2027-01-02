"""Tests for causal selection of one additional relation write."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_switch as run


class Switch(unittest.TestCase):
    def test_change_tie_and_fallback(self):
        state = np.zeros((1, 3, 8, 3))
        state[0, 0, :, 1] = 1.0
        state[0, 0, 3, 0] = 1.0
        state[0, 1, 1, 1] = 1.0
        state[0, 1, 4:, 2] = 1.0
        stop = np.array([[1, 2, 0]])
        modes, seen = run.triggers(state, stop)
        np.testing.assert_array_equal(modes["internal"], [[3, 4, 7]])
        np.testing.assert_array_equal(seen, [[True, True, False]])
        np.testing.assert_array_equal(modes["next"], stop + 1)
        np.testing.assert_array_equal(modes["last"], 7)

    def test_no_lookahead(self):
        rng = np.random.default_rng(256901)
        state = rng.random((2, 8, 8, 3))
        stop = rng.integers(0, 4, (2, 8))
        steps = np.tile([1, 2, 4, 5, 10, 18, 35, 63], (2, 1))
        active = np.arange(64) >= steps[np.arange(2)[:, None], stop, None] + 2

        def trace(state):
            modes, _ = run.triggers(state, stop)
            return run.visibility(steps, stop, modes["internal"], active)[1]

        before = trace(state)
        for t in range(1, 8):
            altered = state.copy()
            altered[:, :, t:] = rng.random(altered[:, :, t:].shape)
            mask = np.arange(64) < steps[0, t]
            np.testing.assert_array_equal(before[..., mask], trace(altered)[..., mask])

    def test_before_receipt(self):
        steps = np.array([[2, 3, 8, 9, 15, 21, 27, 39]])
        stop = np.array([[0]])
        visible = np.arange(64)[None, None, :] >= 4
        used, trace = run.visibility(steps, stop, stop + 1, visible)
        np.testing.assert_array_equal(used, visible)
        np.testing.assert_array_equal(trace[..., 3:5], [[[0, 2]]])

    def test_gate(self):
        rows = {j: {"lower": 0.1} for j in range(60)}
        p = {
            j: {"protected": {k: {"mean": 0.0} for k in run.score.PROTECT}}
            for j in range(2)
        }
        self.assertTrue(run.qualified(rows, p))
        for lower in [0.0, -0.1, None]:
            rows[59]["lower"] = lower
            self.assertFalse(run.qualified(rows, p))
        rows[59]["lower"] = 0.1
        p[0]["protected"]["returnedRule"]["mean"] = -1.0e-9
        self.assertFalse(run.qualified(rows, p))


if __name__ == "__main__":
    unittest.main()
