"""Synthetic contrasts and paired stream resampling for R8474."""

import unittest

import numpy as np
from rtm_repair_memodaycap_grade import grade


class DayCapGradeTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(8192) % 64
        self.age = self.t % 16
        self.target = np.zeros(8192, dtype=np.int64)
        self.choice = np.ones((2, 3, 8192, 24), dtype=np.int8)
        self.choice[..., 0] = 0

    def test_adaptation_uses_soft_and_lag_not_fixed_or_unbounded(self):
        self.choice[0, :, :, 4] = 0
        self.choice[0, :, :, 6] = 0
        self.choice[1, :, :, 3] = 0
        self.choice[0, :, :, 23] = 0
        self.choice[1, :, :, 19] = 0
        result = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(result["sizes"], [8192, 1536, 6144, 384])
        np.testing.assert_array_equal(
            result["delta"][1, 0], [1, 1, 1, 0, 1, 0, 1, 1, 0]
        )
        np.testing.assert_array_equal(
            result["delta"][1, 1], [1, 1, 0, 1, 1, 1, 0, 1, 1]
        )
        np.testing.assert_array_equal(result["adaptation"], [True, False])
        np.testing.assert_array_equal(result["intrinsic"], [False, False])
        np.testing.assert_array_equal(result["learnedBenefit"], [False, True])
        self.choice[1, :, :, 3] = 1
        self.choice[1, :, :, 5] = 0
        self.choice[0, :, :, 23] = 1
        self.choice[1, :, :, 19] = 1
        self.choice[1, :, :, 18] = 0
        self.choice[0, :, self.t == 4, 0] = 1
        self.choice[0, :, self.age >= 4, 1] = 0
        result = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(result["adaptation"], [False, False])
        np.testing.assert_array_equal(result["intrinsic"], [True, False])
        np.testing.assert_array_equal(result["delta"][0, 1, -2:], [0, 0])

    def test_benefit_requires_switched_fixed_and_overall_unbounded_leads(self):
        switched = (self.age < 4) & (self.t > self.age)
        # Model zero ties fixed during switches only. Model one ties
        # unbounded overall. Both pass the separate adaptation criteria.
        self.choice[0, :, switched, 4] = 0
        self.choice[1, :, :, 6] = 0
        result = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(result["adaptation"], [True, True])
        np.testing.assert_array_equal(result["learnedBenefit"], [False, False])
        # A switched lead over unbounded is not required.
        self.choice[0, :, switched, 4] = 1
        self.choice[1, :, ~switched, 6] = 1
        result = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(result["learnedBenefit"], [True, True])

    def test_benefit_requires_positive_overall_lower_bound_against_fixed(self):
        # Each stream gains on switches and loses the same number elsewhere.
        # The lone extra win gives a positive point estimate but zero lower bound.
        switched = (self.age < 4) & (self.t > self.age)
        self.choice[0, :, ~switched, 4] = 0
        self.choice[0, :, (self.age >= 4) & (self.age < 7), 0] = 1
        self.choice[0, :, 4, 0] = 0
        result = grade(self.choice, self.target, self.age)
        self.assertGreater(result["delta"][0, 0, 3], 0)
        self.assertEqual(result["interval"][0, 0, 3, 0], 0)
        self.assertGreater(result["interval"][1, 0, 3, 0], 0)
        np.testing.assert_array_equal(result["learnedBenefit"], [False, True])

    def test_paired_direct_sampling_of_uneven_subsets(self):
        rng = np.random.default_rng(645)
        period = np.repeat(rng.integers(7, 42, size=128), 64)
        age = self.t % period
        target = rng.integers(4, size=8192)
        choice = rng.integers(4, size=self.choice.shape)
        result = grade(choice, target, age)
        self.assertEqual(
            set(result),
            {
                "counts",
                "sizes",
                "accuracy",
                "delta",
                "interval",
                "adaptation",
                "intrinsic",
                "learnedBenefit",
            },
        )
        hit = choice == target[:, None]
        draws = np.random.default_rng(847404).integers(128, size=(4096, 128))
        masks = (
            self.t >= 0,
            (self.t >= period) & (age <= 3),
            age >= 4,
            (age == 0) & (self.t >= period),
        )

        def gaps(rate):
            learned = rate[..., 7:19].max(-1)
            direct = rate[..., [*range(7, 19), 20, 21, 22, 23]].max(-1)
            baseline = [rate[..., j] for j in (1, 2, 3, 4, 5, 6, 19)]
            return rate[..., :1] - np.stack([*baseline, learned, direct], axis=-1)

        for i, mask in enumerate(masks):
            accuracy = hit[:, :, mask].mean((1, 2))
            np.testing.assert_array_equal(result["counts"][i], hit[:, :, mask].sum(2))
            np.testing.assert_allclose(result["accuracy"][i], accuracy)
            np.testing.assert_allclose(result["delta"][i], gaps(accuracy), atol=1e-12)
            per_stream = (hit.mean(1) * mask[:, None]).reshape(2, 128, 64, 24).sum(2)
            totals = mask.reshape(128, 64).sum(1)
            reps = []
            for block in np.split(draws, 64):
                rate = per_stream[:, block].sum(2) / totals[block].sum(1)[:, None]
                reps.append(gaps(rate))
            limits = np.percentile(np.concatenate(reps, axis=1), [2.5, 97.5], axis=1)
            np.testing.assert_allclose(
                result["interval"][i], limits.transpose(1, 2, 0), atol=1e-12
            )

    def test_invalid_codes_and_empty_draws(self):
        with self.assertRaisesRegex(ValueError, "switched"):
            grade(self.choice, self.target, self.t)
        with self.assertRaisesRegex(ValueError, "steady"):
            grade(self.choice, self.target, self.t % 2)
        rare = self.t.copy()
        rare[-1] = 0
        with self.assertRaisesRegex(ValueError, "resampled"):
            grade(self.choice, self.target, rare)
        with self.assertRaises(ValueError):
            grade(self.choice[..., :23], self.target, self.age)
        self.choice[0, 1, 0, 23] = -1
        with self.assertRaises(ValueError):
            grade(self.choice, self.target, self.age)
