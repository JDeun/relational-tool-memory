"""Synthetic boundary cases for service-pair gains and exact confirmation."""

import unittest

import numpy as np
from rtm_repair_memotopicfresh_metrics import evaluate


def example():
    first = np.arange(32) % 2
    target = 6 + np.column_stack((first, 1 - first, first, 1 - first))
    success = np.zeros((2, 32, 16, 3), bool)
    for k, count in enumerate((20, 22, 24)):
        success[:, :count, 0, k] = True
    for j, count in enumerate((18, 19, 23, 23, 23), 1):
        success[:, :count, j, 2] = True
    # Neither direct column wins every resample despite the original tie.
    success[:, :16, 6, 2] = True
    success[:, 8:24, 15, 2] = True
    amount = np.where(
        success[:, :, None],
        target[None, :, :, None, None],
        13 - target[None, :, :, None, None],
    )
    selected = np.zeros((2, 32, 16), bool)
    selected[:, 24:] = True
    receipt = np.where(selected, first[None, :, None], -1)
    return target, amount, selected, receipt


def assign(amount, target, model, arm, count, rule=2):
    amount[model, :count, :, arm, rule] = target[:count]
    amount[model, count:, :, arm, rule] = 13 - target[count:]


class PairMetrics(unittest.TestCase):
    def test_paired_resampling_and_report(self):
        target, amount, selected, receipt = example()
        assign(amount, target, 1, 0, 23, 1)
        z = evaluate(target, amount, selected, receipt)
        self.assertEqual(z["wins"].shape, (2, 32, 16, 3))
        self.assertEqual(z["counts"].dtype, np.int64)
        self.assertEqual(z["delta"].dtype, np.float64)
        self.assertEqual(z["interval"].shape, (2, 3, 2))
        self.assertEqual(z["expectation"].dtype, np.float64)
        np.testing.assert_array_equal(z["counts"][:, 0], [[20, 22, 24], [20, 23, 24]])
        np.testing.assert_array_equal(z["delta"], np.array([[6, 5, 8]] * 2) / 32)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["internal"], [True, False])
        np.testing.assert_array_equal(z["audit"], [True, True])
        np.testing.assert_array_equal(z["fixed"][:, :, 0], True)
        np.testing.assert_array_equal(z["expectation"][:, 0], 26)
        # Differences against two tied direct columns are the number of
        # sampled pairs in [16,24) or [0,8) respectively. Take the smaller.
        draw = np.random.default_rng(809802).integers(32, size=(4096, 32))

        def count(a, b):
            return ((draw >= a) & (draw < b)).sum(axis=1)

        gaps = np.stack(
            (count(18, 24), count(19, 24), np.minimum(count(16, 24), count(0, 8)))
        )
        interval = np.percentile(gaps / 32, [2.5, 97.5], axis=1).T
        for recorded in z["interval"]:
            np.testing.assert_array_equal(recorded, interval)
        self.assertFalse(
            np.array_equal(interval[2], np.percentile(count(16, 24) / 32, [2.5, 97.5]))
        )

    def test_one_wrong_row_and_individual_gates(self):
        target, amount, selected, receipt = example()
        amount[0, 0, 3, 0, 2] = 13 - target[0, 3]
        assign(amount, target, 1, 0, 21, 0)
        z = evaluate(target, amount, selected, receipt)
        self.assertFalse(z["wins"][0, 0, 0, 2])
        np.testing.assert_array_equal(z["improved"], [False, False])
        for arm in (1, 2, 3, 4, 5, 15):
            target, amount, selected, receipt = example()
            assign(amount, target, 0, arm, 24)
            # Two paired wins satisfy the raw margin, but their lower bound is zero.
            assign(amount, target, 1, 2, 22)
            z = evaluate(target, amount, selected, receipt)
            np.testing.assert_array_equal(z["improved"], True)
            np.testing.assert_array_equal(z["internal"], False)
            self.assertEqual(z["delta"][1, 1], 2 / 32)
            self.assertEqual(z["interval"][1, 1, 0], 0)

    def test_audit_budget_and_thresholds(self):
        target, amount, selected, receipt = example()
        assign(amount, target, 0, 6, 18)
        assign(amount, target, 1, 6, 18)
        selected[:, :, 0] = False
        selected[0, 20:28, 0] = True
        selected[1, 19:27, 0] = True
        receipt = np.where(selected, target[None, :, 0, None] - 6, -1)
        z = evaluate(target, amount, selected, receipt)
        np.testing.assert_array_equal(z["fixed"][:, :, 0].sum(1), [28, 27])
        np.testing.assert_array_equal(z["fixed"][:, :, 6].sum(1), [26, 26])
        np.testing.assert_array_equal(z["audit"], [True, False])
        assign(amount, target, 0, 6, 19)
        z = evaluate(target, amount, selected, receipt)
        self.assertFalse(z["audit"][0])
        # Receipt values, rather than the selection mask alone, determine the fix.
        receipt[0, 27, 0] ^= 1
        z = evaluate(target, amount, selected, receipt)
        self.assertFalse(z["fixed"][0, 27, 0])
        np.testing.assert_array_equal(
            z["fixed"][~selected], z["wins"][..., 2][~selected]
        )

    def test_bad_shapes_and_audit_evidence(self):
        inputs = example()
        for j in range(4):
            bad = list(inputs)
            bad[j] = bad[j][:-1]
            with self.assertRaises(ValueError):
                evaluate(*bad)
        for field, index, value in (
            (0, (0, 0), 7),
            (1, (0, 2, 1, 1, 2), 8),
            (2, (0, 0, 1), True),
            (3, (1, 0, 1), 0),
            (3, (0, 31, 1), -1),
            (3, (1, 31, 1), 2),
        ):
            bad = example()
            bad[field][index] = value
            with self.assertRaises(ValueError):
                evaluate(*bad)
