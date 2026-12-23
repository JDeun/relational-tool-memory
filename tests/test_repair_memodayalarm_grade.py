"""Synthetic checks for stream pairing, eligibility and comparator selection."""

import unittest

import numpy as np
from rtm_repair_memodayalarm_grade import grade


class DayAlarmGradeTest(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros(8192, dtype=np.int64)
        self.choice = np.ones((2, 3, 8192, 16), dtype=np.int8)
        self.t = np.arange(8192) % 64
        self.age = self.t % 16

    def test_switch_windows_and_gates(self):
        self.choice[:, :, :, 0] = 0
        self.choice[:, :, :, 1] = 0
        switched = (self.t >= 16) & (self.age < 4)
        self.choice[:, :, switched, 1] = 1
        # One equally good constant and one equally good Bayes control.
        self.choice[1, :, :, 3] = 0
        self.choice[1, :, :, 15] = 0
        z = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(z["sizes"], 128 * np.array([64, 12, 48, 3]))
        np.testing.assert_array_equal(z["accuracy"][:, 0, 1], [52 / 64, 0, 1, 0])
        np.testing.assert_array_equal(z["adaptation"], [True, False])
        np.testing.assert_array_equal(z["intrinsic"], [True, False])
        np.testing.assert_array_equal(z["delta"][1, 1], [1, 1, 0, 1, 1, 1, 0])
        # A lower steady rate or losing the lag comparison blocks adaptation.
        self.choice[0, :, self.t == 4, 0] = 1
        self.choice[1, :, :, 3] = 1
        self.choice[1, :, :, 4] = 0
        z = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(z["adaptation"], False)
        np.testing.assert_array_equal(z["intrinsic"], [True, False])

    def test_paired_bootstrap_by_direct_indexing(self):
        rng = np.random.default_rng(61)
        self.target = rng.integers(4, size=8192)
        self.choice = rng.integers(4, size=self.choice.shape)
        period = np.repeat(rng.integers(9, 29, size=128), 64)
        age = self.t % period
        z = grade(self.choice, self.target, age)
        hits = self.choice == self.target[:, None]
        draws = np.random.default_rng(846204).integers(128, size=(4096, 128))
        masks = (
            self.t >= 0,
            (self.t >= period) & (age < 4),
            age >= 4,
            (self.t >= period) & (age == 0),
        )

        def compare(values):
            rivals = [values[..., i] for i in (1, 2, 3, 4, 11)]
            rivals += [
                values[..., 5:11].max(-1),
                values[..., [5, 6, 7, 8, 9, 10, 12, 13, 14, 15]].max(-1),
            ]
            return values[..., :1] - np.stack(rivals, -1)

        for i, mask in enumerate(masks):
            actual = hits[:, :, mask]
            np.testing.assert_array_equal(z["counts"][i], actual.sum(2))
            rates = actual.mean((1, 2))
            np.testing.assert_allclose(z["accuracy"][i], rates)
            np.testing.assert_allclose(z["delta"][i], compare(rates), atol=1e-12)
            # Use the same selected stream indices on seed means and counts.
            per_stream = (hits.mean(1) * mask[:, None]).reshape(2, 128, 64, 16).sum(2)
            denom = mask.reshape(128, 64).sum(1)
            gaps = []
            for batch in np.split(draws, 32):
                rate = per_stream[:, batch].sum(2) / denom[batch].sum(1)[:, None]
                gaps.append(compare(rate))
            ci = np.percentile(np.concatenate(gaps, 1), [2.5, 97.5], axis=1)
            np.testing.assert_allclose(
                z["interval"][i], ci.transpose(1, 2, 0), atol=1e-12
            )

    def test_reject_empty_and_invalid_subsets(self):
        with self.assertRaisesRegex(ValueError, "switched"):
            grade(self.choice, self.target, self.t)
        with self.assertRaisesRegex(ValueError, "steady"):
            grade(self.choice, self.target, np.zeros_like(self.t))
        rare = self.t.copy()
        rare[-1] = 0
        with self.assertRaisesRegex(ValueError, "resampled"):
            grade(self.choice, self.target, rare)
        with self.assertRaises(ValueError):
            grade(self.choice, self.target, self.age - 1)
        self.choice[1, 0, 1, 2] = 4
        with self.assertRaises(ValueError):
            grade(self.choice, self.target, self.age)
