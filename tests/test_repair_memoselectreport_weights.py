"""Synthetic routing checks using separately enumerated ordered observations."""

import unittest
from itertools import product
from math import log

import numpy as np
from rtm_repair_memofreshaudit_weights import weights as reference
from rtm_repair_memoselectreport_weights import weights


def enumerate_cases(switch, gap):
    result = np.zeros((6, 3))
    for audit in product((False, True), repeat=4):
        mass = np.zeros(2)
        for before, after, correct in product((0, 1), repeat=3):
            value = 0.5 * (switch if before != after else 1 - switch)
            for hit in audit[:3]:
                value *= 0.9 if before == hit else 0.1
            value *= 0.9 if after == audit[3] else 0.1
            value *= 0.9 if after == correct else 0.1
            mass[correct] += value
        p = mass[1] / mass.sum()
        log_odds = log(p / (1 - p))
        sign = 1 if log_odds > 0 else -1
        choices = (
            sign if abs(log_odds) > gap + 1e-12 else 0,
            sign if abs(log_odds) > gap / 4 + 1e-12 else 0,
            sign if abs(p - 0.5) >= 0.2 - 1e-12 else 0,
            1,
            0,
            sign if abs(log_odds) > 1e-12 else 0,
        )
        for arm, direction in enumerate(choices):
            if direction == 0:
                result[arm, 0] += mass.sum()
            elif direction > 0:
                result[arm, 1:] += mass[::-1]
            else:
                result[arm, 1:] += mass
    return result


class TestSelectiveWeights(unittest.TestCase):
    def test_explicit_posterior_and_axes(self):
        gap = np.linspace(0, 10, 256).reshape(2, 128)
        result = weights(gap)
        self.assertEqual(result.shape, (2, 2, 128, 6, 3))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result.sum(-1), 1, rtol=0, atol=1e-15)
        self.assertTrue((result >= 0).all())
        for env, d in enumerate((0.02, 0.5)):
            for model, word in (
                (0, 0),
                (0, 10),
                (0, 45),
                (0, 101),
                (1, 5),
                (1, 60),
                (1, 127),
            ):
                expected = enumerate_cases(d, gap[model, word])
                np.testing.assert_allclose(
                    result[env, model, word], expected, rtol=0, atol=1e-14
                )

    def test_limiting_policies(self):
        gap = np.zeros((2, 128))
        gap[1] = 1000
        result = weights(gap)
        previous = reference()
        for env in range(2):
            for new, old in ((2, 0), (3, 4), (4, 5)):
                np.testing.assert_array_equal(
                    result[env, :, :, new], np.tile(previous[env, old], (2, 128, 1))
                )
            for j in (0, 1):
                np.testing.assert_array_equal(
                    result[env, 0, :, j], result[env, 0, :, 5]
                )
                np.testing.assert_array_equal(
                    result[env, 1, :, j], result[env, 1, :, 4]
                )

    def test_independent_boundary_tolerance(self):
        # When the source redraws independently, one fresh audit implies
        # predictive accuracy .82 or .18, irrespective of all old audits.
        odds = log(41 / 9)
        gap = np.zeros((2, 128))
        gap[0, :4] = odds + np.array([-2e-12, -0.5e-12, 0, 2e-12])
        gap[1] = 4 * gap[0]
        result = weights(gap)[1]
        for i in (0, 1):
            np.testing.assert_array_equal(result[i, 0, i], [0, 0.82, 0.18])
            np.testing.assert_array_equal(result[i, 1:4, i], np.tile([1, 0, 0], (3, 1)))
        np.testing.assert_array_equal(result[0, 2, 1], [0, 0.82, 0.18])
        np.testing.assert_array_equal(result[1, 2, 0], [1, 0, 0])

    def test_reject_bad_gaps(self):
        gap = np.zeros((2, 128))
        for value in (
            gap[0],
            gap.T,
            gap.astype(np.float32),
            gap - 1,
            gap + np.inf,
            gap + np.nan,
        ):
            with self.assertRaises(ValueError):
                weights(value)
