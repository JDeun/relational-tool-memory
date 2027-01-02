"""R7167 synthetic weighted counts and interaction-gain boundaries."""

import unittest

import numpy as np
from rtm_repair_softjoint_counts import totals


class JointCounts(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(167)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.decision = np.zeros((2, 4, 2, 2, 2, 3, 25, 128), np.int8)
        self.passed = np.ones(2, bool)

    def report(self):
        return totals(self.decision, self.index, self.passed)

    def test_all_scenarios_against_conditional_averages(self):
        self.decision[:] = self.rng.integers(
            -1, 2, size=self.decision.shape, dtype=np.int8
        )
        result = self.report()
        self.assertEqual(set(result), {"mean", "delta", "leave", "accepted", "both"})
        self.assertEqual(result["mean"].shape, (5, 5, 2, 3, 25))
        self.assertEqual(result["delta"].shape, (5, 2, 7))
        self.assertEqual(result["leave"].shape, (8, 5, 2, 7))
        self.assertEqual(result["accepted"].shape, (2, 7))
        self.assertEqual(result["both"].shape, (7,))
        hits = np.where(self.decision == 0, 0.5, self.decision == self.truth).mean(2)
        iid = np.average(
            np.average(hits, axis=2, weights=[4, 1]), axis=2, weights=[4, 1]
        )
        copied = 0.8 * hits[:, :, 0, 0] + 0.2 * hits[:, :, 1, 1]
        grid = np.stack([(1 - c) * iid + c * copied for c in (0, 0.25, 0.5, 0.75, 1)])
        priors = ([7, 1, 1, 1], [1, 0, 0, 0], [8, 0, 1, 1], [5, 3, 1, 1], [0, 0, 1, 1])
        rates = np.stack([np.average(grid, axis=2, weights=w) for w in priors])
        np.testing.assert_allclose(result["mean"], rates.mean(-1), atol=1e-14, rtol=0)
        for omit in [None, *range(8)]:
            keep = np.ones(128, bool) if omit is None else self.index[:, 0] != omit
            target = result["delta"] if omit is None else result["leave"][omit]
            for i, m in np.ndindex(5, 2):
                fixed, independent, joint = rates[i, :, m][..., keep].mean((0, -1))
                candidates = np.stack([fixed, independent, joint])
                gain = joint - independent
                expected = [
                    joint[23] - x
                    for x in (
                        fixed[23],
                        independent[23],
                        max(candidates[:, 0]),
                        max(candidates[:, 24]),
                        candidates[:, 1:23].max(),
                    )
                ]
                expected.extend([gain[23] - gain[24], gain[23] - max(gain[1:23])])
                np.testing.assert_allclose(target[i, m], expected, atol=1e-14, rtol=0)

    def test_inclusive_one_percentage_point(self):
        # Two ties to hits plus a third tie changed with probability 0.7*0.8.
        i, j, k = [np.flatnonzero(self.index[:, 0] == g)[0] for g in range(3)]
        self.decision[..., 2, 23, [i, j]] = self.truth[[i, j]]
        self.decision[:, 0, :, 0, :, 2, 23, k] = self.truth[k]
        result = self.report()
        np.testing.assert_array_equal(result["delta"][0], 0.01)
        self.assertTrue(result["both"].all())
        self.decision[1, 0, 0, 0, :, 2, 23, k] = 0
        np.testing.assert_array_equal(self.report()["accepted"].all(1), [True, False])
        self.passed[0] = False
        self.assertFalse(self.report()["accepted"].any())

    def test_reselect_after_averaging(self):
        # The winner between these readers varies with error persistence.
        self.decision[..., 2, 23, :] = self.truth
        for b, t in np.ndindex(2, 2):
            self.decision[:, :, :, b, t, 2, 1, :] = (
                self.truth if b == t else -self.truth
            )
            self.decision[:, :, :, b, t, 2, 22, :] = (
                self.truth if b == 0 else -self.truth
            )
        result = self.report()
        np.testing.assert_array_equal(
            result["mean"][0, :, 1, 2, 1], [0.68, 0.76, 0.84, 0.92, 1]
        )
        np.testing.assert_array_equal(result["delta"][..., [4, 6]], 0.16)

    def test_direct_gain_compares_same_reader(self):
        self.decision[..., 2, 23, :] = self.truth
        self.decision[..., 1, 1, :] = -self.truth
        self.decision[..., 2, 1, :] = 0
        self.decision[..., 1, 22, :] = self.truth
        self.decision[..., 2, 22, :] = self.truth
        self.decision[..., 1, 24, :] = -self.truth
        self.decision[..., 2, 24, :] = self.truth
        result = self.report()
        np.testing.assert_array_equal(result["delta"][..., 5], -0.5)
        np.testing.assert_array_equal(result["delta"][..., 6], 0)
        self.assertFalse(result["both"][5:].any())

    def test_strict_reselection_by_group(self):
        self.decision[..., 2, 23, :] = self.truth
        for method, reader, g in ((0, 1, 3), (1, 22, 7)):
            other = np.where(self.index[:, 0] == g, 0, self.truth)
            self.decision[..., method, 0, :] = other
            self.decision[..., 2, reader, :] = other
        result = self.report()
        for column in (2, 4, 6):
            np.testing.assert_array_equal(result["delta"][..., column], 1 / 16)
            np.testing.assert_array_equal(result["leave"][[3, 7], ..., column], 0)
            np.testing.assert_array_equal(result["leave"][0, ..., column], 1 / 14)
        np.testing.assert_array_equal(
            result["both"], [True, True, False, True, False, True, False]
        )

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            totals(self.decision[..., :24, :], self.index, self.passed)
        with self.assertRaises(ValueError):
            totals(self.decision, self.index, self.passed.astype(int))
        self.decision.flat[0] = 2
        with self.assertRaises(ValueError):
            self.report()
        self.decision.fill(0)
        self.index[0, 1] ^= 1
        with self.assertRaises(ValueError):
            self.report()
