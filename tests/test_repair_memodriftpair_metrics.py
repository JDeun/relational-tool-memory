"""Synthetic boundaries for pair scoring under independent service changes."""

import unittest

import numpy as np
from rtm_repair_memodriftpair_metrics import evaluate


def fixture():
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    target[1::2] = 13 - target[1::2]
    amount = np.broadcast_to(target[None, ..., None], (2, 32, 4, 2, 19)).copy()
    # Each member of a comparator family initially ties its rival, with
    # different winning pairs. A single wrong answer suffices for a loss.
    wins = np.zeros((32, 19), bool)
    for arm, limit in enumerate((24, 16, 18, 23, 20, 0, 0, 23)):
        wins[:limit, arm] = True
    wins[8:24, 5] = True
    wins[6:24, 6] = True
    wins[:12, 9] = True
    wins[12:24, 18] = True
    values = amount[:, :, 0, 0, :]
    values[:] = np.where(wins[None], values, 13 - values)
    return target, amount, np.ones(2, bool)


def change_count(target, amount, model, arm, count):
    amount[model, ..., arm] = target
    amount[model, count:, 3, 1, arm] = 13 - target[count:, 3, 1]


class PairMetrics(unittest.TestCase):
    def test_reselect_all_families_for_every_sample(self):
        z = evaluate(*fixture())
        self.assertEqual(z["wins"].shape, (2, 32, 19))
        self.assertEqual(z["counts"].dtype, np.int64)
        self.assertEqual(z["accuracy"].shape, (2, 2, 19))
        self.assertEqual(z["accuracy"].dtype, np.float64)
        self.assertEqual(z["interval"].shape, (2, 3, 2))
        np.testing.assert_array_equal(z["counts"][:, 0], 24)
        np.testing.assert_array_equal(z["accuracy"][:, :, 0], [[120 / 128, 1.0]] * 2)
        np.testing.assert_array_equal(z["delta"], np.array([[8, 6, 12]] * 2) / 32)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], True)
        draw = np.random.default_rng(810402).integers(32, size=(4096, 32))
        # For each pair of tied rivals, the slot gain counts mass in the
        # missing prefix or suffix. Use the smaller gain on each redraw.
        for k, n in enumerate((8, 6, 12)):
            left = (draw < n).sum(axis=1)
            right = ((draw >= 24 - n) & (draw < 24)).sum(axis=1)
            limits = np.percentile(np.minimum(left, right) / 32, [2.5, 97.5])
            np.testing.assert_array_equal(z["interval"][:, k], np.tile(limits, (2, 1)))
            self.assertFalse(
                np.array_equal(limits, np.percentile(right / 32, [2.5, 97.5]))
            )

    def test_accuracy_cutoff_per_condition(self):
        for axis, states in enumerate(((0, 3), (1, 2))):
            target, amount, restored = fixture()
            for model, errors in enumerate((19, 20)):
                change_count(target, amount, model, 0, 32)
                for i in range(errors):
                    pair, state, query = 24 + i % 8, states[i // 16], (i // 8) % 2
                    amount[model, pair, state, query, 0] = (
                        13 - target[pair, state, query]
                    )
            z = evaluate(target, amount, restored)
            np.testing.assert_array_equal(z["counts"][:, 0], 24)
            np.testing.assert_array_equal(
                z["accuracy"][:, axis, 0], np.array([109, 108]) / 128
            )
            np.testing.assert_array_equal(z["accuracy"][:, 1 - axis, 0], 1)
            np.testing.assert_array_equal(z["improved"], [True, False])
            np.testing.assert_array_equal(z["internal"], [True, False])

    def test_improvement_and_recovery(self):
        target, amount, restored = fixture()
        restored[1] = False
        z = evaluate(target, amount, restored)
        np.testing.assert_array_equal(z["improved"], [True, False])
        np.testing.assert_array_equal(z["internal"], [True, False])
        restored[:] = True
        change_count(target, amount, 0, 4, 21)
        change_count(target, amount, 1, 0, 23)
        change_count(target, amount, 1, 4, 19)
        np.testing.assert_array_equal(
            evaluate(target, amount, restored)["improved"], False
        )

    def test_ablation_and_lower_bound(self):
        for method in (1, 2, 5, 6, 9, 14, 18):
            target, amount, restored = fixture()
            change_count(target, amount, 0, method, 22)
            change_count(target, amount, 1, method, 23)
            z = evaluate(target, amount, restored)
            np.testing.assert_array_equal(z["improved"], True)
            np.testing.assert_array_equal(z["internal"], False)
            self.assertEqual(z["delta"][0].min(), 2 / 32)
            self.assertEqual(z["interval"][0, :, 0].min(), 0)
        target, amount, restored = fixture()
        change_count(target, amount, 0, 3, 24)
        change_count(target, amount, 1, 7, 24)
        np.testing.assert_array_equal(
            evaluate(target, amount, restored)["internal"], False
        )

    def test_invalid_layout(self):
        for i in range(3):
            bad = list(fixture())
            bad[i] = bad[i][:-1]
            with self.assertRaises(ValueError):
                evaluate(*bad)
        target, amount, restored = fixture()
        for bad in (
            (target[:, ::-1, ::-1].astype(float), amount, restored),
            (target[:, [1, 0, 2, 3]], amount, restored),
            (target, amount + 1, restored),
            (target, amount, restored.astype(int)),
        ):
            with self.assertRaises(ValueError):
                evaluate(*bad)
