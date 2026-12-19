"""Unit checks for the cause-only intervention and timing of repairs."""

import unittest

import numpy as np
import rtm_carry_online_budget_cause_repair as run
import rtm_carry_online_budget_cause_repair_score as score


class TestRepair(unittest.TestCase):
    def test_direction_and_inverse(self):
        x = np.arange(32, dtype=float).reshape(2, 2, 8)
        x[:, 0, 4:7] = [0.2, 0.3, 0.4]
        expected = x.copy()
        restored, a, b = run.versions(x)
        np.testing.assert_array_equal(x, expected)
        np.testing.assert_array_equal(restored, expected)
        for y, order in ((a, [6, 4, 5]), (b, [5, 6, 4])):
            target = expected.copy()
            target[:, 0, 4:7] = expected[:, 0, order]
            np.testing.assert_array_equal(y, target)
        x[0, 0, 4] = 0.9
        with self.assertRaises(AssertionError):
            run.versions(x)

    def test_repeated_input_row(self):
        right = np.arange(12).reshape(1, 2, 3, 2)
        wrong = -right
        index = np.array([[1, 2], [1, 0]])
        mapping, data = score.join(index, right, wrong)
        self.assertEqual(mapping.tolist(), [[1, 2], [4, 3]])
        for axis, (early, late) in enumerate(
            ((wrong, wrong), (wrong, right), (right, right))
        ):
            for k, r in enumerate((early, late)):
                np.testing.assert_array_equal(
                    data[axis][:, :, mapping[k]], r[:, :, index[k]]
                )

    def test_no_backdating(self):
        initial = np.array([[0.5, 0.5, 0.5, 0.5]])
        wrong = np.array([[0.5, 0.4, 0.2, 0.4]])
        partial = np.array([[0.5, 0.4, 0.3, 0.4]])
        fresh = np.array([[False, False, True, False]])
        middle = np.array([[False, True, False, True]])
        data = score.measures(
            1.0, initial, initial, wrong, partial, initial, middle, fresh
        )

        def value(key):
            return data[0, score.METRICS.index(key)]

        np.testing.assert_allclose(value("bothVsWrong"), [0, 0, 0.39, 0], atol=1e-15)
        np.testing.assert_allclose(value("earlyLoss"), [0, 0.11, 0, 0.11], atol=1e-15)
        np.testing.assert_allclose(value("lateResidual"), [0, 0, 1, 0])
        with self.assertRaises(AssertionError):
            score.repair(fresh, initial, wrong, initial, initial)
        with self.assertRaises(AssertionError):
            score.repair(fresh, initial, wrong, partial, partial)
