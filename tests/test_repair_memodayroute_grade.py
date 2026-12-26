"""Matched source and day comparisons over synthetic quartet allocations."""

import unittest

import numpy as np
from rtm_repair_memodayroute_grade import ARMS, CONTRASTS, SOURCE_CONTRASTS, grade
from rtm_repair_memodayroute_recount import recount


class DayRouteGrade(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros(8192, dtype=int)
        self.choice = np.ones((3, 2, 3, 8192, 36), dtype=np.int8)
        self.choice[0, ..., 0] = 0
        self.offset = np.arange(8192) % 256
        self.selected = self.offset < 64
        self.stale = self.offset < np.array([8, 16, 12])[:, None]
        self.changed = self.offset < np.array([4, 6, 3])[:, None]

    def args(self):
        return self.choice, self.target, self.selected, self.stale, self.changed

    def test_source_denominators_and_decisions(self):
        self.assertEqual(
            (len(ARMS), len(CONTRASTS), len(SOURCE_CONTRASTS)), (36, 19, 4)
        )
        self.choice[0, 0, :, :, 5] = 0
        self.choice[0, 1, :, :, 32] = 0
        self.choice[2, 1, :, :, 0] = 0
        self.choice[1, 1, :, :, 27] = 0
        z = grade(*self.args())
        self.assertEqual(z["counts"].shape, (3, 2, 3, 36))
        np.testing.assert_array_equal(z["freshCounts"], np.array([56, 48, 52]) * 32)
        np.testing.assert_array_equal(z["changedCounts"], np.array([4, 6, 3]) * 32)
        np.testing.assert_array_equal(z["sourceDelta"] * 64, [8, 4, 2, -1])
        np.testing.assert_array_equal(z["sourceInterval"][:, 0], z["sourceDelta"])
        self.assertTrue(z["routing"])
        np.testing.assert_array_equal(z["useful"], [True, False])
        np.testing.assert_array_equal(z["location"], [False, True])
        np.testing.assert_array_equal(z["intrinsic"], [True, False])
        np.testing.assert_array_equal(
            z["delta"][0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1]
        )
        np.testing.assert_array_equal(
            z["delta"][1], [1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0]
        )
        recount(*self.args(), z)

    def test_clustered_improvement_and_rate_thresholds(self):
        # Two large gains from just two groups leave a zero lower bound.
        self.stale[0] = False
        self.stale[1] = self.selected & (np.arange(8192) < 512)
        self.changed[:] = False
        self.choice[1, 0, :, 512:, 0] = 0
        # A gain of one order in each quartet is too small for intrinsic.
        self.choice[0, 1, :, self.offset > 0, 24] = 0
        self.choice[0, 0, :, :, 23] = 0
        z = grade(*self.args())
        self.assertGreater(z["sourceDelta"][0], 0.05)
        self.assertEqual(z["sourceInterval"][0, 0], 0)
        self.assertFalse(z["routing"])
        np.testing.assert_array_equal(z["useful"], [False, True])
        np.testing.assert_array_equal(z["location"], [False, True])
        np.testing.assert_array_equal(z["intrinsic"], [False, False])
        self.assertGreater(z["interval"][1, 17, 0], 0)
        recount(*self.args(), z)

    def test_paired_draws_and_corruptions(self):
        rng = np.random.default_rng(971)
        self.target[:] = rng.integers(4, size=8192)
        self.choice[:] = rng.integers(4, size=self.choice.shape, dtype=np.int8)
        stream = rng.integers(4, size=(32, 64))
        self.selected = (stream[:, None, :] == np.arange(4)[None, :, None]).ravel()
        self.stale = self.selected & (rng.random((3, 8192)) < 0.42)
        self.changed = self.stale & (rng.random((3, 8192)) < 0.31)
        z = grade(*self.args())
        recount(*self.args(), z)
        # Compare one representative outcome of each type from raw paired
        # quartet sums, reselecting the direct reader after every resample.
        draws = np.random.default_rng(851604).integers(32, size=(4096, 32))
        error = self.changed[1].astype(int) - self.changed[0]
        reduction = error.reshape(32, 256).sum(1)[draws].sum(1) / 2048
        np.testing.assert_array_equal(
            z["sourceInterval"][2], np.quantile(reduction, [0.025, 0.975])
        )
        hit = self.choice[0, 0] == self.target[:, None]
        groups = hit.sum(0).reshape(32, 256, 36).sum(1)
        rate = groups[draws].sum(1) / 24576
        baseline = rate[:, [*range(8, 24), *range(25, 33)]].max(1)
        np.testing.assert_allclose(
            z["interval"][0, 18],
            np.quantile(rate[:, 0] - baseline, [0.025, 0.975]),
            rtol=0,
            atol=1e-14,
        )
        for key in ("delta", "sourceInterval", "freshCounts", "routing", "intrinsic"):
            old = z[key]
            altered = ~old if old.dtype.kind == "b" else old + 1
            with self.assertRaises(AssertionError):
                recount(*self.args(), {**z, key: altered})

    def test_malformed_masks_and_budgets(self):
        # Same number of queries with an invalid quartet at time zero.
        bad = self.selected.copy()
        bad[0], bad[65] = False, True
        for col, x in (
            (0, self.choice[..., :35]),
            (2, bad),
            (2, self.selected.astype(int)),
            (3, self.changed[:2]),
            (4, ~self.changed),
        ):
            args = list(self.args())
            args[col] = x
            with self.assertRaises(ValueError):
                grade(*args)
            with self.assertRaises(ValueError):
                recount(*args, {})
