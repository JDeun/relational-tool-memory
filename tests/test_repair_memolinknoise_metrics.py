"""Synthetic paired tests for R8174, with no model or stored output."""

import unittest

import numpy as np
from rtm_repair_memolinknoise_metrics import metrics
from test_repair_memolinkexpand_metrics import TABLE


def fixture():
    i = np.arange(8192)
    state, code, nxt = i % 4, (i // 4) % 8, i % 3 + 1
    common = (i % 4 == 0).astype(np.int64)
    current = np.repeat(TABLE[code, state, None], 6, axis=1)
    future = np.repeat(TABLE[code, None, 1:], 6, axis=1)
    probe = np.tile([2, 3, 0], (8192, 6, 1))
    probe[:, :, 2] = [5, 1, 6, 4, 0, 1]
    current[common == 1, 1] ^= 1
    future[:4096, 2] ^= 1
    current[:, 3] ^= 1
    future[:, 4] ^= 1
    return (
        state,
        code,
        nxt,
        common,
        {"current": current, "future": future, "probe": probe},
    )


class NoiseMetricsTest(unittest.TestCase):
    def test_shared_cases_and_paired_differences(self):
        z = metrics(*fixture())
        np.testing.assert_array_equal(
            z["counts"][:3], [[8192, 8192], [6144, 8192], [8192, 4096]]
        )
        np.testing.assert_array_equal(z["rate"], [1, 0.875, 0.75, 0.5, 0.5, 1])
        np.testing.assert_array_equal(z["delta"], [0.125, 0.25, 0.5, 0.5, 0])
        np.testing.assert_array_equal(z["groupN"], [6144, 2048])
        np.testing.assert_array_equal(z["groupHits"].sum(0), z["counts"])
        np.testing.assert_array_equal(z["groupRate"][:, 1], [1, 0.5])
        np.testing.assert_array_equal(z["usage"].sum(1), 8192)
        np.testing.assert_array_equal(z["usage"].argmax(1), [5, 1, 6, 4, 0, 1])
        draw = np.random.default_rng(817304).integers(32, size=(4096, 32))
        expected = np.percentile((draw < 16).mean(1) / 2, [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][1], expected)
        np.testing.assert_array_equal(z["passed"], True)
        self.assertTrue(z["improved"])

    def test_corrected_and_harmed_outcomes(self):
        args = fixture()
        h = args[-1]
        h["current"][1, 0] ^= 1
        h["future"][:5, 1] ^= 1
        h["future"][5:9, 0] ^= 1
        z = metrics(*args)
        np.testing.assert_array_equal(z["saved"], [2048, 5])
        np.testing.assert_array_equal(z["lost"], [1, 4])
        np.testing.assert_array_equal(
            z["saved"] - z["lost"], z["counts"][0] - z["counts"][1]
        )

    def test_three_distinct_gates(self):
        for arm, required, gate in ((1, 6, 0), (2, 2, 1), (3, 2, 1), (4, 2, 2)):
            args = fixture()
            h = args[-1]
            h["future"][:, arm] = h["future"][:, 0]
            h["current"][:, arm] = h["current"][:, 0]
            stream = h["current"][:, arm].reshape(32, 256)
            stream[:, :required] ^= 1
            self.assertTrue(metrics(*args)["improved"])
            stream[:, required - 1] ^= 1
            bad = metrics(*args)
            np.testing.assert_array_equal(bad["passed"], np.arange(3) != gate)
            self.assertFalse(bad["improved"])

    def test_weak_interval_and_empty_stratum(self):
        state, code, nxt, common, h = fixture()
        common[:] = 0
        h["future"][256:, 2] = h["future"][256:, 0]
        z = metrics(state, code, nxt, common, h)
        self.assertGreater(z["delta"][1], 0.002)
        self.assertEqual(z["interval"][1, 0], 0)
        np.testing.assert_array_equal(z["passed"], [True, False, True])
        np.testing.assert_array_equal(z["groupRate"][1], 0)
        self.assertEqual(z["groupN"][1], 0)

    def test_invalid_check_schedule(self):
        args = fixture()
        args[-1]["probe"][1, 1, 2] = 6
        with self.assertRaisesRegex(ValueError, "no-recheck"):
            metrics(*args)
        args[-1]["probe"][1, 1, 2] = 3
        with self.assertRaisesRegex(ValueError, "exact check"):
            metrics(*args)
