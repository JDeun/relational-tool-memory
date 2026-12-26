"""Synthetic guard thresholds, silent staleness and paired group resampling."""

import unittest

import numpy as np
from rtm_repair_memodayecho_grade import ARMS, SUBSETS, grade
from rtm_repair_memodayecho_recount import recount


class DayEchoGrade(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(8192) % 64
        self.age = self.t % 16
        self.target = np.zeros(8192, dtype=int)
        self.choice = np.ones((2, 3, 8192, 28), dtype=np.int8)
        self.pos = np.arange(8192) % 256
        self.selected = self.pos < 64
        self.stale = self.pos < 32
        self.changed = self.pos < 20

    def args(self):
        return (
            self.choice,
            self.target,
            self.age,
            self.selected,
            self.stale,
            self.changed,
        )

    def test_changed_is_nested_and_fresh_excludes_unqueried_orders(self):
        self.assertEqual(
            ARMS[:6],
            (
                "internalGuard",
                "internalAlways",
                "internalTwo",
                "internalLearn",
                "internalFreshOnly",
                "internalConfidence",
            ),
        )
        self.assertEqual(ARMS[25], "resetGuard")
        self.assertEqual(SUBSETS[4:], ("stale", "fresh", "changed"))
        # Two losses and ten repairs per group. For the first model the guard
        # prevents both losses. The second model's learned selector already did.
        self.choice[:, :, self.pos < 2, 2] = 0
        self.choice[:, :, self.pos < 2, 0] = 0
        self.choice[1, :, self.pos < 2, 3] = 0
        for col in (0, 1, 3):
            self.choice[:, :, (self.pos >= 32) & (self.pos < 42), col] = 0
        score = grade(*self.args())
        np.testing.assert_array_equal(
            score["sizes"], [8192, 1536, 6144, 384, 1024, 1024, 640]
        )
        np.testing.assert_array_equal(
            score["counts"][4:, :, 0, 0], [[64, 64], [320, 320], [64, 64]]
        )
        np.testing.assert_array_equal(score["robust"], [True, False])
        for key in ("protect", "useful", "intrinsic"):
            np.testing.assert_array_equal(score[key], [True, True])
        np.testing.assert_array_equal(score["saved"], np.full((2, 3), 64))
        np.testing.assert_array_equal(score["fixes"], np.full((2, 3), 320))
        np.testing.assert_array_equal(
            score["delta"][4:, :, 10], [[2 / 32] * 2, [0] * 2, [2 / 20] * 2]
        )
        recount(*self.args(), score)

    def test_robust_needs_minimum_gain_and_positive_lower_bounds(self):
        # Just one learned error per group for one seed is a positive
        # difference but falls short of 0.2 percentage points.
        self.choice[:, :, self.pos == 0, 0:4] = 0
        self.choice[0, 0, self.pos == 0, 3] = 1
        self.choice[0, :, self.pos == 0, 1] = 1
        # For model one the guard beats Learn but merely ties Always.
        self.choice[1, :, self.pos == 0, 3] = 1
        out = grade(*self.args())
        self.assertGreater(out["interval"][0, 0, 2, 0], 0)
        self.assertGreater(out["delta"][0, 1, 2], 0.002)
        np.testing.assert_array_equal(out["robust"], [False, False])
        # A large benefit concentrated in one group can still include zero.
        self.choice[0, :, :20, 0] = 0
        self.choice[0, :, :, 3] = self.choice[0, :, :, 0]
        self.choice[0, :, :20, 3] = 1
        out = grade(*self.args())
        self.assertGreater(out["delta"][0, 0, 2], 0.002)
        self.assertEqual(out["interval"][0, 0, 2, 0], 0)
        self.assertFalse(out["robust"][0])

    def test_unequal_denominators_paired_resampling_and_corruption(self):
        rng = np.random.default_rng(681)
        self.target[:] = rng.integers(4, size=8192)
        self.age = self.t % np.repeat(rng.integers(7, 40, size=128), 64)
        self.stale = self.selected & (rng.random(8192) < 0.45)
        self.changed = self.stale & (rng.random(8192) < 0.66)
        self.choice[:] = rng.integers(4, size=self.choice.shape)
        self.choice[..., 0] = np.where(
            self.stale | (rng.random((2, 3, 8192)) < 0.3),
            self.choice[..., 2],
            self.choice[..., 1],
        )
        score = grade(*self.args())
        recount(*self.args(), score)
        mask = self.changed
        correct = self.choice == self.target[:, None]
        stream = (
            (correct.mean(axis=1) * mask[:, None]).reshape(2, 128, 64, 28).sum(axis=2)
        )
        sizes = mask.reshape(128, 64).sum(axis=1)
        draws = np.random.default_rng(850204).integers(32, size=(4096, 32))
        reps = []
        for draw in np.split(draws, 64):
            ix = (draw[..., None] * 4 + np.arange(4)).reshape(len(draw), 128)
            rates = stream[:, ix].sum(axis=2) / sizes[ix].sum(axis=1)[:, None]
            direct = rates[..., [*range(6, 18), *range(19, 25)]].max(axis=-1)
            reps.append(rates[..., 0] - direct)
        bounds = np.percentile(np.concatenate(reps, 1), [2.5, 97.5], axis=1)
        np.testing.assert_allclose(score["interval"][6, :, 9], bounds.T, atol=1e-12)
        score["interval"][6, 0, 9, 1] += 0.01
        with self.assertRaisesRegex(AssertionError, "interval"):
            recount(*self.args(), score)

    def test_invalid_and_empty_masks(self):
        for broken in (self.changed.astype(int), self.changed[:-1], self.selected):
            args = (*self.args()[:-1], broken)
            with self.assertRaises(ValueError):
                grade(*args)
            with self.assertRaises(ValueError):
                recount(*args, {})
        self.stale[90] = True
        with self.assertRaises(ValueError):
            grade(*self.args())
        self.stale[90] = False
        self.changed[1:] = False
        with self.assertRaisesRegex(ValueError, "resampled"):
            grade(*self.args())
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            recount(*self.args(), {})
