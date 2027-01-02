"""Synthetic checks of paired, budget-preserving stream-group comparisons."""

import unittest

import numpy as np
from rtm_repair_memodaythird_grade import ARMS, grade


class DayThirdGrade(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(8192) % 64
        self.age = self.t % 16
        self.target = np.zeros(8192, dtype=np.int8)
        self.choice = np.ones((2, 3, 8192, 23), dtype=np.int8)
        self.choice[..., 0] = 0

    def test_same_allocation_only_and_separate_gates(self):
        self.assertEqual(ARMS[0], "internalGain")
        self.assertEqual(ARMS[12:15], ("resetGain", "off", "archive"))
        # Perfect readers using another allocation must stay out of the maxima.
        self.choice[..., [5, 10, 17, 22]] = 0
        self.choice[0, :, :, 19] = 0
        self.choice[1, :, :, 1] = 0
        # A one-order advantage per group clears the allocation threshold
        # but falls below the required gain over two probes.
        tied = np.arange(8192) % 256 != 0
        self.choice[0, :, tied, 2] = 0
        self.choice[0, :, tied, 3] = 0
        out = grade(self.choice, self.target, self.age)
        np.testing.assert_array_equal(out["sizes"], [8192, 1536, 6144, 384])
        np.testing.assert_array_equal(out["allocation"], [True, False])
        np.testing.assert_array_equal(out["useful"], [False, True])
        np.testing.assert_array_equal(out["intrinsic"], [False, True])
        np.testing.assert_array_equal(
            out["delta"][0, 0], [1, 1 / 256, 1 / 256, 1, 1, 1, 0, -1, 1]
        )
        np.testing.assert_array_equal(out["delta"][0, 1], [0, 1, 1, 1, 1, 1, 1, -1, 0])
        self.choice[1, :, :, 13] = 0
        self.choice[0, :, :, 2] = 0
        self.choice[0, :, :64, 2] = 1
        out = grade(self.choice, self.target, self.age)
        self.assertGreater(out["delta"][0, 0, 1], 0.002)
        self.assertEqual(out["interval"][0, 0, 1, 0], 0)
        self.assertFalse(out["allocation"][0])
        self.assertFalse(out["intrinsic"][1])

    def test_group_bootstrap_reselects_both_maxima(self):
        rng = np.random.default_rng(439)
        period = np.repeat(rng.integers(8, 50, size=128), 64)
        age = self.t % period
        target = rng.integers(4, size=8192)
        choices = rng.integers(4, size=self.choice.shape, dtype=np.int8)
        out = grade(choices, target, age)
        draws = np.random.default_rng(848104).integers(32, size=(4096, 32))
        hit = choices == target[:, None]
        masks = (
            self.t >= 0,
            (self.t >= period) & (age <= 3),
            age >= 4,
            (age == 0) & (self.t >= period),
        )

        def gaps(rate):
            learned = rate[..., [4, 8]].max(-1)
            direct = rate[..., [4, 8, 14, 15, 19]].max(-1)
            baseline = [rate[..., j] for j in (1, 2, 3, 12, 13)]
            return np.stack(
                [
                    *(rate[..., 0] - r for r in (*baseline, learned, direct)),
                    rate[..., 15] - rate[..., 17],
                    rate[..., 19] - rate[..., 21],
                ],
                axis=-1,
            )

        for i, mask in enumerate(masks):
            rates = hit[:, :, mask].mean((1, 2))
            np.testing.assert_array_equal(out["counts"][i], hit[:, :, mask].sum(2))
            np.testing.assert_allclose(out["accuracy"][i], rates)
            np.testing.assert_allclose(out["delta"][i], gaps(rates), atol=1e-12)
            by_stream = (hit.mean(1) * mask[:, None]).reshape(2, 128, 64, 23).sum(2)
            sizes = mask.reshape(128, 64).sum(1)
            reps = []
            for draw in np.split(draws, 64):
                streams = (draw[..., None] * 4 + np.arange(4)).reshape(len(draw), 128)
                rate = by_stream[:, streams].sum(2) / sizes[streams].sum(1)[:, None]
                reps.append(gaps(rate))
            limit = np.percentile(np.concatenate(reps, axis=1), [2.5, 97.5], axis=1)
            np.testing.assert_allclose(
                out["interval"][i], limit.transpose(1, 2, 0), atol=1e-12
            )

    def test_invalid_and_empty_replicates(self):
        with self.assertRaisesRegex(ValueError, "switched"):
            grade(self.choice, self.target, self.t)
        rare = self.t.copy()
        rare[-1] = 0
        with self.assertRaisesRegex(ValueError, "resampled"):
            grade(self.choice, self.target, rare)
        with self.assertRaises(ValueError):
            grade(self.choice[..., :-1], self.target, self.age)
        self.choice[1, 1, 10, 17] = 4
        with self.assertRaises(ValueError):
            grade(self.choice, self.target, self.age)
