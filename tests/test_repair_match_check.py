"""Synthetic checks of unconditional risk for inspection/reader crossovers."""

import unittest

import numpy as np
from rtm_repair_match_check import check


def enumerate_cases(buy, choice, weight):
    """Evaluate each possible true field and report separately."""
    m, n, k = buy.shape
    result = np.zeros((m, len(choice), k, 3))
    for i, j, t in np.ndindex(m, len(choice), k):
        for row, fault, flip in np.ndindex(n, 2, 2):
            ask = buy[i, row, t]
            response = fault ^ flip
            final = response if ask else choice[j, row, t]
            wrong = final != fault
            result[i, j, t] += weight[row, fault, flip] * np.array(
                [wrong, ask, wrong and not ask]
            )
    return result


class MatchCheckTest(unittest.TestCase):
    def test_asymmetric_joint_distribution(self):
        rng = np.random.default_rng(6208)
        buy = rng.random((3, 7, 4)) < 0.4
        choice = rng.random((5, 7, 4)) < 0.7
        weight = rng.random((7, 2, 2))
        weight[0] = 0
        weight /= weight.sum()
        result = check(buy, choice, weight)
        self.assertEqual(result.shape, (3, 5, 4, 3))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(
            result, enumerate_cases(buy, choice, weight), atol=1e-15
        )

    def test_always_ask_and_never_ask(self):
        weight = np.array([[[0.125, 0.375], [0.25, 0.25]]], dtype=np.float32)
        policies = np.array([[[True]], [[False]]])
        readers = np.array([[[True]], [[False]]])
        out = check(policies, readers, weight)
        np.testing.assert_array_equal(out[0, :, 0], [[0.625, 1, 0], [0.625, 1, 0]])
        np.testing.assert_array_equal(out[1, :, 0], [[0.5, 0, 0.5], [0.5, 0, 0.5]])

    def test_skipped_mass_not_conditional_rate(self):
        weight = np.zeros((2, 2, 2))
        weight[0, 1, 1] = 0.75
        weight[1, 0, 0] = 0.25
        policies = np.array([[[True, False], [False, True]]])
        readers = np.array([[[False, False], [True, True]]])
        out = check(policies, readers, weight)
        np.testing.assert_array_equal(
            out[0, 0], [[1.0, 0.75, 0.25], [0.75, 0.25, 0.75]]
        )

    def test_blocks_and_label_reversal(self):
        rng = np.random.default_rng(6212)
        buy = rng.random((2, 1031, 3)) < 0.5
        choice = rng.random((3, 1031, 3)) < 0.5
        weight = rng.random((1031, 2, 2))
        weight /= weight.sum()
        result = check(buy, choice, weight)
        reverse = check(buy[:, ::-1], ~choice[:, ::-1], weight[::-1, ::-1, :])
        np.testing.assert_allclose(result, reverse, atol=2e-15, rtol=0)
        np.testing.assert_allclose(
            result, enumerate_cases(buy, choice, weight), atol=3e-15, rtol=0
        )

    def test_reject_bad_shapes_types_and_probabilities(self):
        yes = np.ones((1, 2, 3), dtype=bool)
        weight = np.full((2, 2, 2), 0.125)
        for malformed in (yes[0], yes[:0], yes[:, :1], yes[:, :, :2], yes.astype(int)):
            with self.assertRaises(ValueError):
                check(malformed, yes, weight)
            with self.assertRaises(ValueError):
                check(yes, malformed, weight)
        negative = weight.copy()
        negative[0, 0] = [-0.125, 0.375]
        for malformed in (
            weight[0],
            weight * 0.99,
            weight * 2,
            negative,
            np.full_like(weight, np.nan),
            np.full_like(weight, np.inf),
        ):
            with self.assertRaises(ValueError):
                check(yes, yes, malformed)
