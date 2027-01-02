"""One-bit limit, conditional path timing, and suffix invariance."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_one_receipt_open as stage

plan = stage.plan


class ChoiceTests(unittest.TestCase):
    def test_ties_and_suffix(self):
        v = np.zeros((3, 64, 2))
        v[0, 1] = [0.005, 0.005]
        v[1, 3] = [0.001, 0.006]
        v[2, 63] = [0.001, 0.002]
        expected = [[1, 0], [3, 1], [63, 1]]
        np.testing.assert_array_equal(plan.choose(v), expected)
        for i, (t, _) in enumerate(expected):
            v[i, t + 1 :] = 0.2
        np.testing.assert_array_equal(plan.choose(v), expected)

    def test_only_selected_record(self):
        with patch.object(
            stage.panel.receipt, "open_record", return_value=True
        ) as verify:
            self.assertTrue(stage.selected("client", ["first", "second"], 1, 0))
            verify.assert_called_once_with("second", "client", 1)
        with self.assertRaises(AssertionError):
            stage.selected(None, [], 0, -1)

    def test_prefix_and_conditionals(self):
        w = np.ones((2, 4, 4)) * 0.25
        p = np.tile([0.0, 1.0, 0.0, 1.0], (2, 4, 1))
        base, sides, values = plan.split(w, p)
        np.testing.assert_array_equal(values[:, :, 0], 0.25)
        np.testing.assert_array_equal(values[:, :, 1], 0.0)
        paths = plan.paths(base, sides, np.array([[1, 0], [0, 1]]))
        np.testing.assert_array_equal(paths[0, 0], 0.5)
        np.testing.assert_array_equal(paths[0, 1:, 1], 1.0)
        np.testing.assert_array_equal(paths[0, 1:, 0], 0.0)
        np.testing.assert_array_equal(paths[1], 0.5)
        with self.assertRaises(AssertionError):
            plan.paths(base, sides, np.array([[4, 0], [2, 0]]))
