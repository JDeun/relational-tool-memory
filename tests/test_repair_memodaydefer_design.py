"""Synthetic recheck eligibility, request pairing and independent probe strata."""

import unittest

import numpy as np
from rtm_repair_memodaydefer_design import design


class DeferDesignTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(913)
        rank = rng.random((256, 4, 8)).argsort(axis=-1).reshape(256, 32)
        self.checked = np.where(rank < 2, rng.integers(8, size=rank.shape), -1)
        self.swap = np.arange(256) ^ 1

    def test_account_and_status_matching(self):
        out = design(self.checked, self.swap)
        self.assertEqual(set(out), {"orders", "plan", "probe"})
        self.assertTrue(all(a.dtype == np.int64 for a in out.values()))
        orders = out["orders"]
        self.assertEqual(orders.shape, (4, 256))
        self.assertTrue(((orders >= 0) & (orders < 128)).all())
        present = self.checked[np.arange(256), orders[0] // 4] >= 0
        np.testing.assert_array_equal(present.reshape(32, 8).sum(axis=1), 2)
        np.testing.assert_array_equal(orders[0] // 4, orders[1] // 4)
        self.assertTrue((orders[0] % 4 != orders[1] % 4).all())
        np.testing.assert_array_equal(orders[1], orders[2])
        np.testing.assert_array_equal(orders[1], orders[3])

    def test_schedule_and_separate_probe_strata(self):
        out = design(self.checked, self.swap)
        self.assertEqual(out["plan"].shape, (128, 4))
        blocks = out["plan"].reshape(32, 4, 4)
        self.assertTrue((np.sort(blocks, axis=2) == np.arange(4)).all())
        self.assertTrue((np.sort(blocks, axis=1) == np.arange(4)[:, None]).all())
        np.testing.assert_array_equal(out["probe"] // 4, np.arange(64))
        rng = np.random.default_rng(871902)
        np.testing.assert_array_equal(out["probe"] % 4, rng.integers(4, size=64))

    def test_replay_ignores_days_and_pair_identities(self):
        out = design(self.checked, self.swap)
        # Day zero counts as rechecked. Neither the day nor the partner is a label.
        for day in (0, 7):
            other = design(np.where(self.checked >= 0, day, -1), np.arange(256) ^ 128)
            for k, v in out.items():
                np.testing.assert_array_equal(v, other[k])

    def test_invalid_inputs(self):
        checked, swap = self.checked, self.swap
        # Eight total rechecks in this row but a different split across batches.
        bad = checked.copy()
        bad[0] = -1
        bad[0, :8] = 0
        for arg in (
            bad,
            checked[:-1],
            checked.astype(float),
            checked - 1,
            np.where(checked < 0, -1, 8),
        ):
            with self.assertRaises(ValueError):
                design(arg, swap)
        for other in (
            swap[:-1],
            swap.astype(float),
            np.arange(256),
            np.roll(np.arange(256), 1),
            swap - 1,
            swap + 1,
        ):
            with self.assertRaises(ValueError):
                design(checked, other)
