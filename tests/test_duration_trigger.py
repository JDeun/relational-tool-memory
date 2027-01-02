import unittest

import numpy as np
from rtm_carry_online_budget_duration_trigger import risk

from research.runtime.rtm_duration_trigger import after_check, gate


class TestTrigger(unittest.TestCase):
    def test_phases(self):
        steps = np.array(
            [
                [1, 2, 3, 4, 5, 10, 12, 38],
                [1, 2, 3, 4, 5, 10, 14, 38],
                [1, 2, 3, 4, 5, 10, 11, 12],
                [1, 2, 3, 4, 5, 10, 14, 47],
            ]
        )
        middle, late = risk.inc.phases(steps)
        ix = (middle.astype(int) + 2 * late)[:, 0]
        decision = after_check(np.eye(3)[ix.ravel()]).reshape(ix.shape)
        for row, start in zip(decision, [38, 14, 64, 14], strict=True):
            np.testing.assert_array_equal(row, np.arange(64) >= start)
        np.testing.assert_array_equal(decision[1], decision[3])
        # A change to the next event must leave earlier outputs unchanged.
        np.testing.assert_array_equal(decision[0, :14], decision[1, :14])

    def test_complementary(self):
        rng = np.random.default_rng(5344)
        phase = np.eye(3)[rng.integers(0, 3, 55)]
        x, y = rng.random((2, 3, 7, 55))
        target = rng.integers(0, 2, 55)
        z, w = gate(phase, x, y), gate(phase, y, x)
        np.testing.assert_array_equal(
            (z - target) ** 2 + (w - target) ** 2, (x - target) ** 2 + (y - target) ** 2
        )
        self.assertTrue(
            np.array_equal(z[..., phase[:, 0] == 1], x[..., phase[:, 0] == 1])
        )
        for bad in (phase[:10], phase + 1, phase * 0, np.nan * phase):
            with self.assertRaises(ValueError):
                gate(bad, x, y)
