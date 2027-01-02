import unittest

import numpy as np
from rtm_change_value import trial, world
from rtm_change_value_score import assess, bootstrap, reconstruct, score
from rtm_change_world import Query


class TerminalAudit(unittest.TestCase):
    def test_independent_scenario(self):
        seed = 318
        p, h, c, b = reconstruct(seed, 8)
        a, y, coins = world(seed, 8)
        np.testing.assert_array_equal(2 * a + y, h)
        np.testing.assert_array_equal(coins, c)
        self.assertEqual(p.shape, (24, 3))
        log = trial(None, "independent", a, y, lambda: Query(coins))
        report, values = assess(p, c, b, log)
        self.assertEqual(report["now"]["gain_over_now"], 0)
        self.assertEqual(len(values["full"]), 24)

    def test_expected(self):
        p = np.array([[0.2, 0.8, 0.6], [0.5, 0.2, 0.3]])
        val = score(p, np.array([0, 1]), np.array([[2, 1], [0, 0]]))
        np.testing.assert_allclose(val, [0.2 + 0.8 * 0.6 + 0.2 * 0.8, 0.2 + 0.5])

    def test_paired_constant(self):
        arr = np.broadcast_to(np.arange(3), (30, 3))
        low, high = bootstrap(arr, 900)
        np.testing.assert_allclose(low, high)
        np.testing.assert_allclose(low, np.arange(3))
