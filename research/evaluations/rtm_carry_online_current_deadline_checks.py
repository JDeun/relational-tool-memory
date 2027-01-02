"""Small checks for R2260–2262."""

import unittest

import numpy as np
import rtm_carry_online_current_deadline as trial


class DeadlineChecks(unittest.TestCase):
    def test_future_alarm_irrelevant(self):
        for d in range(1, 9):
            a = np.arange(-1, 8)
            np.testing.assert_array_equal(
                trial.choose(a, d), [d - 1, *[min(j, d - 1) for j in range(8)]]
            )
        for d in (0, 9):
            with self.assertRaises(ValueError):
                trial.choose(a, d)

    def test_select_from_same_path(self):
        q = np.arange(9 * 2 * 3 * 4).reshape(9, 2, 3, 4)
        steps = np.arange(16).reshape(2, 8)
        p, t, j = trial.select(q, steps, np.array([[-1, 0, 5], [1, 2, 3]]), 4)
        np.testing.assert_array_equal(t, [[3, 0, 3], [9, 10, 11]])
        np.testing.assert_array_equal(p[1, 0], q[2, 1, 0])
        np.testing.assert_array_equal(p[0, 2], q[4, 0, 2])
        np.testing.assert_array_equal(j[1], [1, 2, 3])

    def test_panel_veto_and_tie(self):
        a = {"mean": 0.1, "panelMeans": [0, 0.2, 0.1]}
        b = {"mean": 0.1, "panelMeans": [0.1, 0.3, -0.1]}
        r = {"slot4": {"all": a}, "none": {"returnedRule": b}}
        self.assertFalse(trial.gates(r)["panels"])
        b.update(mean=0, panelMeans=[0, 0, 0])
        self.assertTrue(trial.gates(r)["panels"])
        self.assertFalse(trial.gates(r)["return"])
