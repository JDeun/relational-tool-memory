"""Tests for the common-deadline alarm comparison."""

import unittest

import numpy as np
import rtm_carry_online_current_alarms as trial


class Alarms(unittest.TestCase):
    def test_restore_full_path_or_none(self):
        base = np.array([[[-7], [-8], [-9]]])
        q = np.arange(9 * 3).reshape(9, 1, 3, 1)
        out = trial.restore(base, q, np.array([[-1, 0, 7]]))
        np.testing.assert_array_equal(out[0, :, 0], [-7, 4, 26])

    def test_gate(self):
        rows = {
            "relationOff": {
                "changed": 0.01,
                "all": {"bounds": [0.1, 0.2]},
                "returnedRule": {"bounds": [0.1, 0.3]},
            }
        }
        protected = {k: {"panelMeans": [0, 1, 2]} for k in trial.PROTECTED}
        self.assertTrue(all(trial.gates(rows, protected).values()))
        rows["relationOff"]["changed"] = 0.009
        rows["relationOff"]["returnedRule"]["bounds"][0] = 0
        protected["fault"]["panelMeans"][2] = -0.01
        self.assertFalse(any(trial.gates(rows, protected).values()))

    def test_equal_first_three(self):
        steps = np.arange(8)[None]
        first = np.arange(-1, 8)[None]
        alarms = {"early": first}
        flips = np.zeros((1, 9), int)
        q = np.zeros((9, 1, 9, 64))
        with self.assertRaises(AssertionError):
            trial.select_all(q, steps, flips, alarms)
        alarms["early"] = np.full_like(first, -1)
        _, choices, audit = trial.select_all(q, steps, flips, alarms)
        self.assertTrue((choices["early"] == 3).all())
        self.assertEqual(audit["early"]["frequencies"], [0, 0, 0, 1])
