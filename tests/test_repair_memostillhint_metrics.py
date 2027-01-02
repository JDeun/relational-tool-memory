import unittest

import numpy as np
from rtm_repair_memostillhint_metrics import metrics, selected


class StillHintMetricsTests(unittest.TestCase):
    def test_resampling_with_duplicate_requests_and_ties(self):
        rng = np.random.default_rng(8374)
        gap = rng.integers(7, size=(256, 6)).astype(float)
        one, two = rng.random((2, 256, 4)) < 0.5
        group = rng.permutation(np.arange(256) % 32)
        z = metrics(gap, one, two, group)

        # Independently expand every resampled family before sorting by gap.
        families = np.stack([np.flatnonzero(group % 16 == k) for k in range(16)])
        draw = np.random.default_rng(837404).integers(8, size=(4096, 2, 8))
        draw[:, 1] += 8
        rows = np.sort(families[draw].reshape(4096, 256), axis=1)
        rows = np.vstack((np.arange(256), rows))
        outcomes = []
        flags = selected(gap)
        for j in range(6):
            rank = np.argsort(gap[rows, j], axis=1, kind="stable")
            order = np.take_along_axis(rows, rank, axis=1)
            np.testing.assert_array_equal(
                np.flatnonzero(flags[:, j]), np.sort(order[0, :64])
            )
            count = two[order[:, :64]].sum(axis=1) + one[order[:, 64:]].sum(axis=1)
            outcomes.append(count)
        uniform = (one[rows, 0].sum(1) * 3 + two[rows, 0].sum(1)) / 4
        expected = np.column_stack(
            (
                outcomes[0][:, 0],
                uniform,
                *(y[:, 0] for y in outcomes[1:]),
                *(outcomes[2 + k][:, k] for k in (1, 2, 3)),
                outcomes[0][:, 1],
            )
        )
        np.testing.assert_array_equal(z["counts"], expected[0])
        leads = (expected[:, :1] - expected[:, 1:]) / 256
        delta = np.column_stack(
            (leads[:, :6].min(1), leads[:, 6:9].min(1), leads[:, 9])
        )
        np.testing.assert_array_equal(z["delta"], delta[0])
        bounds = np.quantile(delta[1:], (0.025, 0.975), axis=0).T
        np.testing.assert_allclose(z["interval"], bounds, atol=1e-12, rtol=0)

    def test_same_signal_direct_reader_is_a_separate_gate(self):
        group = np.arange(256) % 32
        gap = np.zeros((256, 6))
        gap[:64, 1:] = 1
        one = np.zeros((256, 4), dtype=bool)
        two = one.copy()
        two[:64, :2] = True
        z = metrics(gap, one, two, group)
        np.testing.assert_array_equal(z["counts"], [64, 16, 0, 0, 0, 0, 0, 0, 0, 0, 64])
        self.assertTrue(z["improved"])
        self.assertFalse(z["internal"])
        two[:, 1] = False
        self.assertTrue(metrics(gap, one, two, group)["internal"])
        one[:, 3] = True
        self.assertFalse(metrics(gap, one, two, group)["improved"])

    def test_reject_invalid_inputs(self):
        for x in (np.nan, np.inf, -0.5):
            with self.assertRaises(ValueError):
                selected(np.full((256, 6), x))
        with self.assertRaises(ValueError):
            selected(np.zeros((256, 6), dtype=np.float32))
        with self.assertRaises(ValueError):
            metrics(
                np.zeros((256, 6)),
                np.zeros((256, 4)),
                np.zeros((256, 4)),
                np.arange(256),
            )
