"""Synthetic checks for a two-order kernel readout and fixed-quota correction."""

import unittest

import numpy as np
import rtm_context_policy as p


def _primal(train, held):
    def unit(row):
        length = np.linalg.norm(row)
        return row / length if length else np.zeros_like(row)

    width = train.shape[2]
    gram = np.eye(width)
    rhs = np.zeros(width)
    for first, second in train:
        a, b = unit(first), unit(second)
        gram += np.outer(a, a) + np.outer(b, b)
        rhs += a - b
    coef = np.linalg.solve(gram, rhs)
    return np.array([[unit(row) @ coef for row in pair] for pair in held])


class ContextReadout(unittest.TestCase):
    def test_ridge_matches_primal_in_both_orders(self):
        rng = np.random.default_rng(37)
        for width in (3, 19):
            train = rng.normal(size=(6, 2, width))
            held = rng.normal(size=(9, 2, width))
            train[0, 1] = held[4, 0] = 0
            train[2] = train[1]
            expected = _primal(train, held)
            actual = p.ridge(train, held)
            self.assertEqual(actual.shape, (9, 2))
            self.assertEqual(actual[4, 0], 0)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            flipped = p.ridge(train[:, ::-1], held[:, ::-1])
            np.testing.assert_allclose(flipped, -expected[:, ::-1], rtol=0, atol=1e-12)

    def test_zero_features_and_unequal_lengths(self):
        held = np.array([[[2.0, 0], [0, 5]], [[0, 0], [-3, 0]]])
        train = np.array([[[7.0, 0], [0, 0]]])
        np.testing.assert_allclose(
            p.ridge(train, held), [[0.5, 0], [0, -0.5]], atol=1e-12
        )
        np.testing.assert_array_equal(
            p.ridge(np.zeros_like(train), held), np.zeros((2, 2))
        )


class ContextPurchases(unittest.TestCase):
    def setUp(self):
        self.prob = np.stack(
            [
                np.full(48, 0.5),
                np.arange(48) / 64,
                np.tile([0.25, 0.75, 0.5, 1.0, 0.0, 0.625], 8),
            ]
        )
        self.truth = (np.arange(48) % 3 == 1).astype(np.uint8)

    def test_exact_quota_and_per_index_tie_keys(self):
        for seed in (583801, 19):
            ranks = np.random.default_rng(seed).permutation(48)
            mask = p.purchase(self.prob, seed=seed)
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, self.prob.shape)
            np.testing.assert_array_equal(mask.sum(axis=1), 12)
            np.testing.assert_array_equal(mask[0], ranks < 12)
            for row, selected in zip(self.prob, mask, strict=True):
                ordered = sorted(range(48), key=lambda i: (abs(row[i] - 0.5), ranks[i]))
                np.testing.assert_array_equal(
                    np.flatnonzero(selected), sorted(ordered[:12])
                )
            np.testing.assert_array_equal(
                p.purchase(self.prob[::-1], seed=seed), mask[::-1]
            )
        np.testing.assert_array_equal(
            p.purchase(self.prob), p.purchase(self.prob, seed=583801)
        )

    def test_fee_replaces_error_only_on_purchased_rows(self):
        mask = p.purchase(self.prob)
        replies = np.where(mask, self.truth, 2).astype(np.uint8)
        expected = (self.prob - self.truth) ** 2
        expected[mask] = 0.04
        actual = p.cost(self.prob, self.truth, mask, replies)
        self.assertEqual(actual.shape, self.prob.shape)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)

    def test_rejects_wrong_quota_even_with_valid_answers(self):
        mask = p.purchase(self.prob)
        mask[0, np.flatnonzero(mask[0])[0]] = False
        mask[1, np.flatnonzero(~mask[1])[0]] = True
        self.assertEqual(mask.sum(), 36)
        with self.assertRaises(ValueError):
            p.cost(
                self.prob,
                self.truth,
                mask,
                np.where(mask, self.truth, 2).astype(np.uint8),
            )

    def test_rejects_leaks_and_inconsistent_paid_replies(self):
        mask = p.purchase(self.prob)
        paid = np.flatnonzero(mask[1])[0]
        unpaid = np.flatnonzero(~mask[1])[0]
        for index, wrong in (
            (unpaid, self.truth[unpaid]),
            (paid, 2),
            (paid, 1 - self.truth[paid]),
            (paid, 3),
        ):
            with self.subTest(index=index, wrong=wrong):
                replies = np.where(mask, self.truth, 2).astype(np.uint8)
                replies[1, index] = wrong
                with self.assertRaises(ValueError):
                    p.cost(self.prob, self.truth, mask, replies)
