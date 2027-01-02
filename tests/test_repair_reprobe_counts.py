"""Synthetic checks for the R7152 joint-error and omission accounting."""

import unittest

import numpy as np
from rtm_repair_reprobe_counts import totals


class ReprobeCounts(unittest.TestCase):
    def setUp(self):
        self.index = np.random.default_rng(152).permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.choice = np.zeros((2, 4, 2, 2, 2, 9, 25, 128), np.int8)
        self.state = np.zeros((4, 2, 2, 2, 9, 16), np.int8)
        self.state[..., 1, :] = 1
        self.second = np.ones((4, 2, 2, 9, 16), np.int8)
        self.second[..., :2, :] = -1
        self.second[..., 2:4, :] = 0
        self.mix = np.array(
            [
                [70, 10, 10, 10],
                [100, 0, 0, 0],
                [80, 0, 10, 10],
                [50, 30, 10, 10],
                [0, 0, 50, 50],
            ],
            np.int8,
        )
        self.passed = np.ones(2, bool)

    def report(self):
        return totals(
            self.choice, self.state, self.second, self.index, self.mix, self.passed
        )

    def test_joint_error_and_routing(self):
        # A hit means that the two errors were equal. Policy 8 repeats
        # only on first-call errors, policy 7 does the opposite.
        self.second[:, :, 1, 8, :] = 0
        self.second[:, :, 0, 7, :] = 0
        for a, b in np.ndindex(2, 2):
            self.choice[:, :, :, a, b, 2:, :, :] = self.truth if a == b else -self.truth
            self.state[:, :, a, b, 2:, :] = int(a != b)
        out = self.report()
        self.assertEqual(
            set(out), {"mean", "quality", "other", "delta", "leave", "accepted", "both"}
        )
        self.assertEqual(out["mean"].shape, (5, 5, 2, 9, 25))
        self.assertEqual(out["quality"].shape, (5, 5, 9, 3))
        self.assertEqual(out["other"].shape, (5, 5, 9))
        self.assertEqual(out["delta"].shape, (5, 5, 2, 5))
        self.assertEqual(out["leave"].shape, (8, 5, 5, 2, 5))
        for p, expect in (
            (2, [0.68, 0.84, 1, 0.84, 1]),
            (4, [0.68, 0.68, 0.68, 0.84, 1]),
            (7, [0.68, 0.76, 0.84, 0.84, 1]),
            (8, [0.68, 0.76, 0.84, 0.84, 1]),
        ):
            np.testing.assert_array_equal(out["mean"][0, :, 1, p, 10], expect)
            np.testing.assert_array_equal(out["quality"][0, :, p, 0], expect)
        np.testing.assert_array_equal(out["other"][..., :4], 0)
        np.testing.assert_array_equal(out["other"][..., 4:7], 1)
        np.testing.assert_array_equal(out["other"][..., 7], 0.2)
        np.testing.assert_array_equal(out["other"][..., 8], 0.8)

    def test_first_reply_routes_by_slot_and_world(self):
        # Only the first two groups, world 0, variant 1 route a first
        # error to a different input. A hit is two consecutive errors.
        self.second[..., 8, :] = 0
        self.second[0, 1, 1, 8, :4] = 1
        self.choice[..., 8, 23, :] = -self.truth
        self.choice[:, :, :, 1, 1, 8, 23, :] = self.truth
        out = self.report()
        for i in range(5):
            w = float(self.mix[i, 0]) / 100 / 2 / 4
            np.testing.assert_allclose(out["other"][i, :, 8], 0.2 * w)
            repeat = np.array([0.04, 0.12, 0.2, 0.12, 0.2])
            other = np.array([0.04, 0.04, 0.04, 0.12, 0.2])
            expected = (1 - w) * repeat + w * other
            np.testing.assert_allclose(out["mean"][i, :, 0, 8, 23], expected)
            np.testing.assert_allclose(
                out["leave"][0, i, :, 0, 0], repeat + w * 4 / 7 * (other - repeat) - 0.5
            )
            np.testing.assert_allclose(
                out["leave"][3, i, :, 0, 0], repeat + w * 8 / 7 * (other - repeat) - 0.5
            )

    def test_one_point_thresholds_and_restoration(self):
        # Turning two ties into hits plus a third on 70% * 80% probability
        # gives exactly one percentage point of gain.
        i, j, k = [np.flatnonzero(self.index[:, 0] == g)[0] for g in range(3)]
        self.choice[..., 8, 23, [i, j]] = self.truth[[i, j]]
        self.choice[:, 0, :, 0, :, 8, 23, k] = self.truth[k]
        # An entirely reversed record on 10% * 20% * half the slots.
        self.state[..., 1, :] = 0
        self.state[1, :, 1, :, 1, :8] = 1
        out = self.report()
        np.testing.assert_array_equal(out["delta"][0, 1], 0.01)
        self.assertEqual(out["quality"][0, 1, 1, 1], 0.01)
        self.assertTrue(out["both"].all())
        self.state[1, :, 1, :, 1, 7] = 0
        self.assertFalse(self.report()["accepted"].any())
        self.state[1, :, 1, :, 1, 7] = 1
        self.choice[0, 0, 0, 0, :, 8, 23, k] = 0
        np.testing.assert_array_equal(self.report()["accepted"].all(1), [False, True])
        self.passed[1] = False
        self.assertFalse(self.report()["accepted"].any())

    def test_quality_compares_with_only_fixed_two_probe_methods(self):
        self.choice[..., 8, 23, :] = self.truth
        self.state[..., 8, :] = 2
        self.state[..., 2:7, :] = 3
        out = self.report()
        self.assertTrue(out["both"].all())
        np.testing.assert_array_equal(out["quality"][0, 1, 8], [0.5, 0.5, 0])
        for p in range(2, 7):
            self.state[..., p, :] = 0
            self.assertFalse(self.report()["accepted"].any())
            self.state[..., p, :] = 3

    def test_recompute_comparators_on_each_omission(self):
        self.choice[..., 8, 23, :] = self.truth
        for left, right in (
            ((0, 23), (7, 23)),
            ((1, 0), (8, 0)),
            ((8, 24), (4, 24)),
            ((3, 1), (8, 22)),
        ):
            for (p, r), g in ((left, 1), (right, 6)):
                self.choice[..., p, r, :] = np.where(
                    self.index[:, 0] == g, 0, self.truth
                )
        out = self.report()
        np.testing.assert_array_equal(out["delta"][..., 0], 0.5)
        np.testing.assert_array_equal(out["delta"][..., 1:], 1 / 16)
        np.testing.assert_array_equal(out["leave"][[1, 6], ..., 1:], 0)
        np.testing.assert_array_equal(out["leave"][3, ..., 1:], 1 / 14)
        np.testing.assert_array_equal(out["both"], [True, False, False, False, False])

    def test_invalid_records_or_hidden_second_response(self):
        for a in (self.index, self.state, self.choice, self.second, self.mix):
            previous = a.flat[0]
            a.flat[0] = 99
            with self.assertRaises(ValueError):
                self.report()
            a.flat[0] = previous
        self.state[2, 0, 0, 1, 1, 12] = 2
        with self.assertRaisesRegex(ValueError, "unused"):
            self.report()
        self.state[2, 0, 0, 1, 1, 12] = 1
        self.choice[0, 1, 0, 0, 1, 0, 2, 8] = 1
        with self.assertRaisesRegex(ValueError, "unused"):
            self.report()
