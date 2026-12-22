"""Synthetic review choices and analytical bootstrap checks for R8114."""

import unittest

import numpy as np
from rtm_repair_memodriftreview_metrics import evaluate


def fixture():
    target = np.tile([[6, 6], [6, 7], [7, 6], [7, 7]], (32, 1, 1))
    target[1::2] = 13 - target[1::2]
    truth = np.zeros(1024, int)
    states = np.zeros((32, 32, 5), int)
    states[:, :2, 0] = 1
    states[:8, :, 2] = 1
    states[-8:, :, 3] = 1
    states[:, :, 4] = 1
    amount = np.broadcast_to(13 - target[None, ..., None], (2, 32, 4, 2, 19)).copy()
    amount[..., 0] = target
    # In each family the first method loses the prefix and its competitor
    # loses the same size suffix. Compare to the better of the two each time.
    for model, lengths in enumerate(((6, 7, 9), (10, 5, 11))):
        for (a, b), n in zip(((9, 18), (1, 5), (2, 6)), lengths, strict=True):
            amount[model, n:, :, :, a] = target[n:]
            amount[model, :-n, :, :, b] = target[:-n]
    return target, amount, truth, states.reshape(1024, 5)


class Reviews(unittest.TestCase):
    def test_paired_resampling_and_order(self):
        z = evaluate(*fixture())
        self.assertEqual(z["state"].shape, (5,))
        self.assertEqual(z["rate"].shape, (2, 5, 19))
        self.assertEqual(z["delta"].shape, (8,))
        self.assertEqual(z["interval"].shape, (8, 2))
        for key in ("state", "rate", "delta", "interval"):
            self.assertEqual(z[key].dtype, np.float64)
        np.testing.assert_array_equal(z["state"], [30 / 32, 1, 24 / 32, 24 / 32, 0])
        np.testing.assert_array_equal(z["rate"][:, :, 0], np.tile(z["state"], (2, 1)))
        lengths = (8, 6, 7, 9, 10, 5, 11)
        np.testing.assert_array_equal(z["delta"], np.array([2, *lengths]) / 32)
        np.testing.assert_array_equal(z["interval"][0], 2 / 32)
        draw = np.random.default_rng(811303).integers(32, size=(4096, 32))
        for i, n in enumerate(lengths, 1):
            left = (draw < n).sum(1)
            right = (draw >= 32 - n).sum(1)
            interval = np.percentile(np.minimum(left, right) / 32, [2.5, 97.5])
            np.testing.assert_array_equal(z["interval"][i], interval)
        self.assertTrue(z["improved"])
        np.testing.assert_array_equal(z["internal"], [True, True])

    def test_general_state_and_action_lookup(self):
        target, amount, truth, states = fixture()
        i = np.arange(len(truth))
        truth[:] = (i // 7 + i % 3) % 4
        states[:] = (i[:, None] // np.arange(1, 6) + np.arange(5)) % 4
        # One incorrect answer must be enough to lose the simultaneous decision.
        amount[1, ::3, :, 1, 0] = 13 - amount[1, ::3, :, 1, 0]
        z = evaluate(target, amount, truth, states)
        expected = np.zeros((2, 5, 19), int)
        for j, chosen in enumerate(states):
            group = j // 32
            for policy, state in enumerate(chosen):
                right = target[group, truth[j]]
                expected[:, policy] += (amount[:, group, state, 0] == right[0]) & (
                    amount[:, group, state, 1] == right[1]
                )
        np.testing.assert_array_equal(z["rate"], expected / 1024)
        np.testing.assert_array_equal(z["state"], (states == truth[:, None]).mean(0))

    def test_state_margins_and_intervals_are_required(self):
        target, amount, truth, states = fixture()
        for unchecked, rival, passes in (
            (52, 21, True),
            (51, 21, False),
            (52, 20, False),
        ):
            states.fill(0)
            # Spread misses across service pairs to isolate the margin gates.
            rows = np.arange(1024).reshape(32, 32).T.ravel()
            states[rows[:unchecked], 0] = 1
            states[rows[:rival], 2:] = 1
            z = evaluate(target, amount, truth, states)
            self.assertTrue((z["interval"][:2, 0] > 0).all())
            self.assertEqual(z["improved"], passes)
            np.testing.assert_array_equal(z["internal"], passes)
        states[:, 2:] = 0
        states[:32, 2:] = 1
        z = evaluate(target, amount, truth, states)
        self.assertGreater(z["delta"][1], 0.02)
        self.assertEqual(z["interval"][1, 0], 0)
        self.assertFalse(z["improved"])
        np.testing.assert_array_equal(z["internal"], False)

    def test_internal_requires_each_family_for_each_model(self):
        for method in (1, 2, 5, 6, 9, 14, 18):
            with self.subTest(method=method):
                target, amount, truth, states = fixture()
                amount[1, 0, :, :, method] = 13 - target[0]
                amount[1, 1:, :, :, method] = target[1:]
                z = evaluate(target, amount, truth, states)
                self.assertTrue(z["improved"])
                self.assertAlmostEqual(z["delta"][5:].min(), 1 / 32)
                self.assertEqual(z["interval"][5:, 0].min(), 0)
                np.testing.assert_array_equal(z["internal"], [True, False])

    def test_invalid_layout_and_values(self):
        for i, bad_value in enumerate((8, 5, 4, -1)):
            bad = list(fixture())
            bad[i].flat[0] = bad_value
            with self.assertRaises(ValueError):
                evaluate(*bad)
            bad[i] = bad[i][1:]
            with self.assertRaises(ValueError):
                evaluate(*bad)
