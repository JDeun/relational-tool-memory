"""Synthetic GPU allocation and cumulative energy accounting for R9299."""

import unittest

import numpy as np
from rtm_repair_memodayfocusgpu_score import extra


class FocusGpuAccounting(unittest.TestCase):
    def setUp(self):
        arm = np.arange(9, dtype=np.int64)
        row = np.arange(24, dtype=np.int64)[:, None]
        # The highest absolute peak is in the last run. The largest
        # incremental allocation is in the first, with no increase on arm 0.
        baseline = 2**34 + row * 2**20 + arm * 256
        peak = baseline + (24 - row) * arm * 512
        self.hits = 389 + arm
        rng = np.random.default_rng(929802)
        order = np.stack([rng.permutation(9) for _ in range(4)])
        counter = np.empty((4, 9, 2), dtype=np.int64)
        start = 2**36
        for repetition, readers in enumerate(order):
            for reader in readers:
                delta = 1000 * (repetition + 1) + 37 * reader
                counter[repetition, reader] = (start, start + delta)
                start += delta + 53
        self.raw = {
            "baseline": baseline,
            "peak": peak,
            "energyOrder": order,
            "counter": counter,
            "energyWall": np.arange(36, dtype=np.int64).reshape(4, 9) + 10**9,
        }
        self.energy = (10000 + 4 * 37 * arm) / (4 * 1024 * self.hits)

    def test_peak_is_increment_above_its_own_baseline(self):
        peak = extra(self.raw, self.hits)["peakBytes"]
        self.assertEqual(peak.dtype, np.int64)
        np.testing.assert_array_equal(peak, 24 * np.arange(9) * 512)

    def test_energy_counts_correct_answers_across_all_repetitions(self):
        result = extra(self.raw, self.hits)
        self.assertEqual(result["energyValid"].dtype, np.bool_)
        self.assertEqual(result["energyMj"].dtype, np.float64)
        np.testing.assert_array_equal(result["energyValid"], np.ones(9, bool))
        np.testing.assert_allclose(result["energyMj"], self.energy, rtol=1e-14, atol=0)

    def test_one_stalled_interval_excludes_only_its_reader(self):
        counter = self.raw["counter"]
        counter[2, 6, 1] = counter[2, 6, 0]
        result = extra(self.raw, self.hits)
        np.testing.assert_array_equal(result["energyValid"], np.arange(9) != 6)
        self.energy[6] = 0
        np.testing.assert_allclose(result["energyMj"], self.energy, rtol=1e-14, atol=0)

    def test_peak_below_baseline_even_once_is_invalid(self):
        self.raw["peak"][10, 7] = self.raw["baseline"][10, 7] - 1
        with self.assertRaises(ValueError):
            extra(self.raw, self.hits)

    def test_reversed_energy_counter_is_invalid(self):
        counter = self.raw["counter"]
        counter[1, 4, 1] = counter[1, 4, 0] - 1
        with self.assertRaises(ValueError):
            extra(self.raw, self.hits)

    def test_energy_per_correct_answer_requires_a_positive_denominator(self):
        for hits in (0, -1):
            with self.subTest(hits=hits):
                self.hits[5] = hits
                with self.assertRaises(ValueError):
                    extra(self.raw, self.hits)

    def test_energy_interval_must_have_positive_elapsed_time(self):
        for duration in (0, -1):
            with self.subTest(duration=duration):
                self.raw["energyWall"][3, 8] = duration
                with self.assertRaises(ValueError):
                    extra(self.raw, self.hits)
