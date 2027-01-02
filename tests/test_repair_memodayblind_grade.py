"""Synthetic cross-seed stream and delayed-feedback grading tests."""

import json
import unittest

import numpy as np
from rtm_repair_memodayblind_grade import grade


def _inputs():
    return (
        np.zeros((2, 3, 8192, 13), dtype=np.int8),
        np.zeros(8192, dtype=np.int64),
        np.arange(8192) % 64,
    )


class DayBlindGrade(unittest.TestCase):
    def test_explicit_mean_first_resampling(self):
        choice, target, age = _inputs()
        rng = np.random.default_rng(539)
        choice[:] = rng.integers(4, size=choice.shape)
        target[:] = rng.integers(4, size=target.shape)
        age[age >= 30] -= 30
        age[age >= 30] -= 30
        z = grade(choice, target, age)
        json.dumps(z, allow_nan=False)
        wins = choice == target[None, None, :, None]
        np.testing.assert_array_equal(z["counts"], wins.sum(axis=2))
        np.testing.assert_allclose(z["accuracy"], wins.mean(axis=(1, 2)))
        step = np.arange(8192) % 64
        mask = ((step >= 30) & (step < 34)) | (step >= 60)
        np.testing.assert_array_equal(z["switched"], wins[:, :, mask].sum(axis=2))
        np.testing.assert_array_equal(z["steady"], wins[:, :, age >= 4].sum(axis=2))
        self.assertEqual(z["switchedN"], 8 * 128)
        self.assertEqual(z["steadyN"], 52 * 128)
        samples = np.random.default_rng(845604).integers(128, size=(4096, 128))
        for model in range(2):
            estimates = []
            for j in range(13):
                actual = wins[model, :, :, j].reshape(3, 128, 64).mean(axis=(0, 2))
                estimates.append(np.r_[actual.mean(), actual[samples].mean(axis=1)])
            (
                a,
                b,
                c,
                d,
                external,
                direct,
                reset,
                wrong,
                off,
                archived,
                static,
                probes,
                full,
            ) = estimates
            strongest = np.maximum.reduce(
                (external, direct, archived, static, probes, full)
            )
            differences = np.column_stack(
                (
                    a - b,
                    c - d,
                    c - d - a + b,
                    a - reset,
                    b - d,
                    a - c,
                    a - wrong,
                    a - external,
                    a - direct,
                    a - off,
                    a - strongest,
                )
            )
            np.testing.assert_allclose(
                z["delta"][model], differences[0], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                z["interval"][model],
                np.percentile(differences[1:], [2.5, 97.5], axis=0).T,
                atol=1e-12,
                rtol=0,
            )

    def test_seed_specific_winners_and_per_draw_reselection(self):
        choice, target, age = _inputs()
        # No reader can switch with the seed. Two dominate in different halves.
        choice.fill(1)
        choice[..., 0] = 0
        choice[:, :2, :4096, 4] = 0
        choice[:, :2, 4096:, 5] = 0
        choice[:, 2, :, 9] = 0
        z = grade(choice, target, age)
        np.testing.assert_allclose(np.array(z["delta"])[:, 10], 2 / 3)
        self.assertLess(z["interval"][0][10][0], 2 / 3)
        self.assertEqual(z["switchedN"], 0)
        np.testing.assert_array_equal(z["switched"], 0)

    def test_independent_criteria_and_two_model_requirement(self):
        choice, target, age = _inputs()
        choice.fill(1)
        choice[..., 0] = 0
        choice[..., 2] = 0
        choice[:, :, age > 0, 1] = 0
        z = grade(choice, target, age)
        for gate in ("feedback", "redundancy", "internal"):
            self.assertTrue(z[gate])
        # The second backbone gains nothing from outcome feedback when
        # probes are present, but still has a large interaction.
        choice[1, :, :, 1] = 0
        choice[1, :, :, 8] = 0
        z = grade(choice, target, age)
        self.assertEqual(z["byModel"]["feedback"], [True, False])
        self.assertEqual(z["byModel"]["internal"], [True, False])
        self.assertFalse(z["internal"] or z["feedback"])
        self.assertTrue(z["redundancy"])
        # Equal effects with and without probes cannot establish redundancy.
        choice[0, :, :, 3] = choice[0, :, :, 1]
        z = grade(choice, target, age)
        self.assertEqual(z["byModel"]["redundancy"], [False, True])
        self.assertFalse(z["redundancy"])

    def test_concentrated_gains_and_invalid_inputs(self):
        choice, target, age = _inputs()
        choice[:, :, :64, 1] = 1
        z = grade(choice, target, age)
        self.assertGreater(z["delta"][0][0], 0.002)
        self.assertEqual(z["interval"][0][0][0], 0)
        self.assertFalse(z["feedback"])
        for bad in (choice[:, :2], choice[..., 1:], choice + 4, choice.astype(float)):
            with self.assertRaises(ValueError):
                grade(bad, target, age)
        with self.assertRaises(ValueError):
            grade(choice, target - 1, age)
        with self.assertRaises(ValueError):
            grade(choice, target, age[:-1])
