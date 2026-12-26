"""Synthetic exact and Monte Carlo checks for one inspection per four requests."""

import unittest

import numpy as np
from rtm_repair_fifth_reference import draw, tiny


class TestFifthReference(unittest.TestCase):
    def test_constant_conditional_loss_has_no_bernoulli_variation(self):
        for loss in (0.0, 0.25, 0.5, 1.0):
            args = ([3, 5, -1], [0.25, 0.5, 0.25], [loss] * 3)
            expected = 1 - 3 * loss / 4
            self.assertEqual(tiny(*args), expected)
            self.assertEqual(draw(*args, 31, 5), (expected, 0.0))

    def test_all_ties_use_exchangeable_order_and_group_se(self):
        mass = np.array([0.125, 0.25, 0.625])
        loss = np.array([0.5, 0.25, 0.75])
        args = (np.zeros(3), mass, loss)
        self.assertAlmostEqual(tiny(*args), 1 - 0.75 * (mass @ loss))
        # First observation always wins. Only the last three contribute loss.
        sample = np.random.default_rng(111).choice(3, size=(91, 4), p=mass)
        actual = 1 - loss[sample[:, 1:]].sum(axis=1) / 4
        mean, se = draw(*args, 91, 111)
        self.assertAlmostEqual(mean, actual.mean())
        self.assertAlmostEqual(se, actual.std(ddof=1) / np.sqrt(91))
        self.assertEqual((mean, se), draw(*args, 91, 111))

    def test_partial_ties_weight_occurrences_not_distinct_states(self):
        args = ([0, 1, 1], [0.5, 0.125, 0.375], [0, 0.25, 0.75])
        # The top class appears with probability 15/16. Conditional on it,
        # the selected loss has mean 1/4 * 1/4 + 3/4 * 3/4.
        expected = 1 - 0.3125 + (15 / 16) * 0.625 / 4
        self.assertAlmostEqual(tiny(*args), expected)
        mean, se = draw(*args, 70000, 91)
        self.assertLess(abs(mean - expected), 5 * se)

    def test_priority_not_loss_determines_purchase(self):
        args = ([3, 2, 4], [0.75, 0.25, 0], [0, 1, 0.75])
        # The higher-loss state is inspected only when all four draws have it.
        self.assertAlmostEqual(tiny(*args), 0.75 + 0.25**4 / 4)
        self.assertEqual(tiny([0], [1], [0.75]), 0.4375)

    def test_invalid_inputs(self):
        for args in (
            ([], [], []),
            ([1, 2], [1], [0]),
            ([[1]], [[1]], [[0]]),
            ([1], [0.9], [0.8]),
            ([1, 2], [-0.5, 1.5], [0, 1]),
            ([np.nan], [1], [0.5]),
            ([1], [np.inf], [0.5]),
            ([1], [1], [-0.1]),
            ([1], [1], [1.1]),
        ):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    tiny(*args)
                with self.assertRaises(ValueError):
                    draw(*args, 10, 23)
        for count, seed in ((1, 0), (5.0, 0), (2, -1), (3, None)):
            with self.assertRaises(ValueError):
                draw([1], [1], [0.5], count, seed)
