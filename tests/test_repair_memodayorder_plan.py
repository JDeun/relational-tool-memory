"""Synthetic order checks for shuffled, immediate and cohort-based revisits."""

import unittest

import numpy as np
import rtm_repair_memodayorder_plan as schedule


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.plan = schedule.plan()

    def test_seeds_and_chronology(self):
        self.assertEqual(self.plan.shape, (3, 128, 2))
        self.assertEqual(self.plan.dtype, np.int64)
        np.testing.assert_array_equal(self.plan, schedule.plan())
        for trace in self.plan:
            for block in range(32):
                np.testing.assert_array_equal(
                    trace[trace[:, 1] == block, 0], np.arange(4)
                )
        first, second, third = self.plan
        rng = np.random.default_rng(873601)
        for p, visit in enumerate(first.reshape(4, 32, 2)):
            order = np.arange(32)
            rng.shuffle(order)
            np.testing.assert_array_equal(visit[:, 0], p)
            np.testing.assert_array_equal(visit[:, 1], order)
        order = np.arange(32)
        np.random.default_rng(873602).shuffle(order)
        np.testing.assert_array_equal(second[:, 0], np.tile(np.arange(4), 32))
        np.testing.assert_array_equal(second[:, 1], np.repeat(order, 4))
        rng = np.random.default_rng(873603)
        order = np.arange(32)
        rng.shuffle(order)
        for cohort, group in zip(
            third.reshape(4, 4, 8, 2), order.reshape(4, 8), strict=True
        ):
            for p, visit in enumerate(cohort):
                expected = group.copy()
                rng.shuffle(expected)
                np.testing.assert_array_equal(visit[:, 0], p)
                np.testing.assert_array_equal(visit[:, 1], expected)

    def test_restore_noncontiguous_batches(self):
        for width, dtype in (
            (1, np.int64),
            (8, np.uint8),
            (3, np.float32),
            (5, np.float64),
        ):
            raw = (
                np.arange(3 * 128 * width)
                .reshape(3, width, 128)
                .astype(dtype)
                .swapaxes(-1, -2)
            )
            saved = raw.copy()
            canonical = schedule.canonical(raw, self.plan)
            self.assertEqual(canonical.dtype, dtype)
            self.assertEqual(canonical.shape, raw.shape)
            for i, visits in enumerate(self.plan):
                for j, (phase, block) in enumerate(visits):
                    np.testing.assert_array_equal(
                        canonical[i, 32 * phase + block], raw[i, j]
                    )
            np.testing.assert_array_equal(raw, saved)

    def test_duplicate_invalid_or_nonchronological_visits(self):
        x = np.ones((3, 128, 1))
        for bad in (
            self.plan[:-1],
            self.plan[:, :, 0],
            self.plan.astype(float),
            self.plan.astype(np.int32),
        ):
            with self.assertRaises(ValueError):
                schedule.canonical(x, bad)
        for pair in ((0, -1), (1, 32), (-1, 0), (4, 0), self.plan[2, 1]):
            bad = self.plan.copy()
            bad[2, 0] = pair
            with self.assertRaises(ValueError):
                schedule.canonical(x, bad)
        bad = self.plan.copy()
        bad[1, [1, 2]] = bad[1, [2, 1]]
        with self.assertRaisesRegex(ValueError, "chronological"):
            schedule.canonical(x, bad)

    def test_invalid_sample_axes_or_dtype(self):
        x = np.ones((3, 128, 1))
        for bad in (
            x[0],
            x[:, :-1],
            x[..., :0],
            x[..., None],
            x.astype(bool),
            x.astype(str),
        ):
            with self.assertRaises(ValueError):
                schedule.canonical(bad, self.plan)
