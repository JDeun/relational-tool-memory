"""Synthetic checks for selective use of an additional diagnostic."""

import unittest

import numpy as np
from rtm_repair_memodayveto_grade import ARMS, grade


class DayVetoGrade(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(8192) % 64
        self.age = self.t % 16
        self.target = np.zeros(8192, dtype=np.int8)
        self.choice = np.ones((2, 3, 8192, 28), dtype=np.int8)
        self.offset = np.arange(8192) % 256

    def test_conditional_thresholds_and_event_rates(self):
        # Per 256 orders, always using the receipt fixes ten, damages eight.
        # Model zero saves 25% and retains 90%, model one saves just 12.5%.
        pos = self.offset
        self.choice[:, :, pos < 10, 1] = 0
        self.choice[:, :, (10 <= pos) & (pos < 18), 2] = 0
        self.choice[0, :, (1 <= pos) & (pos < 12), 0] = 0
        self.choice[1, :, pos < 11, 0] = 0
        out = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(out["sizes"], [8192, 1536, 6144, 384])
        for key, total in (("fixes", 320), ("losses", 256)):
            np.testing.assert_array_equal(out[key], np.full((2, 3), total))
        np.testing.assert_array_equal(out["saved"], [[64] * 3, [32] * 3])
        np.testing.assert_array_equal(out["dropped"], [[32] * 3, [0] * 3])
        np.testing.assert_array_equal(out["delta"][0, :, -2:] * 256, [[2, 1], [1, 0]])
        np.testing.assert_array_equal(out["protect"], [True, False])
        np.testing.assert_array_equal(out["useful"], [True, True])
        np.testing.assert_array_equal(out["intrinsic"], [True, True])
        # Saving more than a quarter cannot compensate for losing two fixes.
        self.choice[0, :, (pos == 1), 0] = 1
        self.choice[0, :, (pos == 12), 0] = 0
        self.choice[1, :, (pos == 10), 0] = 1
        self.choice[1, :, (pos == 9), 0] = 1
        out = grade(self.choice, self.target, self.age)
        self.assertGreater(out["interval"][0, 0, 0, 0], 0)
        np.testing.assert_array_equal(out["protect"], [False, False])
        np.testing.assert_array_equal(out["useful"], [True, False])

    def test_missing_repairs_and_control_eligibility(self):
        self.assertEqual(ARMS[0], "internalLearn")
        self.assertEqual(
            ARMS[24:], ("trainVeto", "resetLearn", "resetAlways", "resetTwo")
        )
        self.choice[..., [0, 2, 25, 26, 27]] = 0
        self.choice[1, :, :, 24] = 0
        out = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(out["protect"], [False, False])
        np.testing.assert_array_equal(out["useful"], [False, False])
        np.testing.assert_array_equal(out["intrinsic"], [True, False])
        np.testing.assert_array_equal(
            out["delta"][0, 1], [1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0]
        )
        self.choice[0, :, :, 18] = 0
        self.choice[1, :, :, 17] = 0
        out = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(out["intrinsic"], [False, False])
        np.testing.assert_array_equal(out["delta"][0, 1, 8:10], [0, 0])

    def test_resample_quartets_with_unequal_denominators(self):
        rng = np.random.default_rng(915)
        target = rng.integers(4, size=8192)
        choice = rng.integers(4, size=self.choice.shape, dtype=np.int8)
        choice[..., 0] = np.where(
            rng.random(choice.shape[:-1]) < 0.5, choice[..., 1], choice[..., 2]
        )
        period = np.repeat(rng.integers(7, 40, size=128), 64)
        age = self.t % period
        result = grade(choice, target, age)
        hit = choice == target[:, None]
        draws = np.random.default_rng(849504).integers(32, size=(4096, 32))
        masks = (
            self.t >= 0,
            (self.t >= period) & (age < 4),
            age >= 4,
            (self.t >= period) & (age == 0),
        )

        def contrasts(rate):
            rivals = [rate[..., k] for k in (1, 2, 3, 4, 5, 24, 25, 18)]
            rivals.append(rate[..., 6:18].max(-1))
            rivals.append(rate[..., [*range(6, 18), *range(19, 25)]].max(-1))
            return np.stack(
                [*(rate[..., 0] - r for r in rivals), rate[..., 28], rate[..., 29]], -1
            )

        restored = hit[..., 0] & ~hit[..., 1]
        lost = ~hit[..., 0] & hit[..., 1]
        full = np.concatenate((hit, restored[..., None], lost[..., None]), axis=-1)
        for i, mask in enumerate(masks):
            rates = full[:, :, mask].mean((1, 2))
            np.testing.assert_array_equal(result["counts"][i], hit[:, :, mask].sum(2))
            np.testing.assert_allclose(result["accuracy"][i], rates[:, :28])
            np.testing.assert_allclose(result["delta"][i], contrasts(rates), atol=1e-12)
            per_stream = (full.mean(1) * mask[:, None]).reshape(2, 128, 64, 30).sum(2)
            sizes = mask.reshape(128, 64).sum(1)
            reps = []
            for draw in np.split(draws, 64):
                streams = (4 * draw[..., None] + np.arange(4)).reshape(len(draw), 128)
                rate = per_stream[:, streams].sum(2) / sizes[streams].sum(1)[:, None]
                reps.append(contrasts(rate))
            bounds = np.percentile(np.concatenate(reps, 1), [2.5, 97.5], axis=1)
            np.testing.assert_allclose(
                result["interval"][i], bounds.transpose(1, 2, 0), atol=1e-12
            )

    def test_reject_empty_subsets_and_bad_columns(self):
        with self.assertRaisesRegex(ValueError, "switched"):
            grade(self.choice, self.target, self.t)
        with self.assertRaises(ValueError):
            grade(self.choice[..., :27], self.target, self.age)
