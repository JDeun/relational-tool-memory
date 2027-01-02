"""Hand-counted paired source failures, with no language panel or capture."""

import unittest
from collections import Counter

import numpy as np
from rtm_repair_memodaydory_stale import distribution, summarize


def rows(*situations):
    return np.array(situations, dtype=np.bool_)


def record(k, masks, gap, wins, ties, cost, joint):
    return {
        "flipped": k,
        "masks": masks,
        "gap": gap,
        "wins": wins,
        "ties": ties,
        "costPass": cost,
        "joint": joint,
    }


class Stale(unittest.TestCase):
    def assertSummary(self, args, expected):
        result = summarize(*args)
        # Derive the two extra diagnostics from explicit swaps on the test arrays.
        a, b, y, ta, tb = args
        for k, entry in enumerate(expected):
            slack = []
            undefined = 0
            for mask in range(1 << len(a)):
                if mask.bit_count() != k:
                    continue
                ha, hb = [
                    sum(
                        int((row[:, :: -1 if mask & (1 << i) else 1] == y[i]).sum())
                        for i, row in enumerate(t)
                    )
                    for t in (a, b)
                ]
                slack.append(21 * tb * ha - 20 * ta * hb)
                undefined += min(ha, hb) == 0
            entry.update(slack=[min(slack), max(slack)], undefined=undefined)
        self.assertEqual(result, expected)
        for item in result:
            for key, value in item.items():
                if key not in ("gap", "slack"):
                    self.assertIs(type(value), int)

    def test_shared_flip_prevents_an_impossible_advantage(self):
        # Both models get the first situation right and the second wrong.
        # Independent failure masks would introduce spurious (4,0) wins.
        y = rows([[1, 0]], [[1, 0]])
        a = rows([[1, 0]], [[0, 1]])
        args = (a, a.copy(), y)
        hist = distribution(*args)
        self.assertTrue(all(isinstance(level, Counter) for level in hist))
        self.assertEqual(
            hist,
            [
                Counter({(2, 2): 1}),
                Counter({(0, 0): 1, (4, 4): 1}),
                Counter({(2, 2): 1}),
            ],
        )
        # Zero hits on both sides is a tie but cannot meet the cost test.
        self.assertSummary(
            (*args, 1, 1),
            [
                record(0, 1, [0, 0], 0, 1, 1, 0),
                record(1, 2, [0, 0], 0, 2, 1, 0),
                record(2, 1, [0, 0], 0, 1, 1, 0),
            ],
        )

    def test_zero_hits_for_either_model_exclude_cost_pass(self):
        y = rows([[1, 0]], [[1, 0]])
        a = rows([[1, 0]], [[0, 1]])
        self.assertEqual(distribution(a, ~a, y)[1], Counter({(4, 0): 1, (0, 4): 1}))
        self.assertSummary(
            (a, ~a, y, 1, 1),
            [
                record(0, 1, [0, 0], 0, 1, 1, 0),
                record(1, 2, [-4, 4], 1, 0, 0, 0),
                record(2, 1, [0, 0], 0, 1, 1, 0),
            ],
        )

    def test_cost_and_accuracy_must_pass_on_the_same_mask(self):
        # At k=1 the (6,0) mask wins with undefined cost. The (2,4) mask
        # passes on cost alone. Each test passes once, never together.
        y = rows([[1, 0], [1, 1]], [[1, 0], [1, 1]])
        a = rows([[0, 1], [1, 0]], [[1, 0], [1, 0]])
        b = rows([[1, 0], [0, 0]], [[0, 1], [0, 0]])
        self.assertEqual(distribution(a, b, y)[1], Counter({(6, 0): 1, (2, 4): 1}))
        self.assertSummary(
            (a, b, y, 1, 2),
            [
                record(0, 1, [2, 2], 1, 0, 1, 1),
                record(1, 2, [-2, 6], 1, 0, 1, 0),
                record(2, 1, [2, 2], 1, 0, 1, 1),
            ],
        )

    def test_one_mask_bit_moves_every_question_of_a_situation(self):
        # Two conflicts flip together. The invariant contributes one hit for
        # A and two for B regardless of which situation failed.
        y = rows(*([[[1, 0], [1, 0], [1, 1]]] * 3))
        a = rows(*([[[1, 0], [1, 0], [1, 0]]] * 3))
        b = rows(*([[[0, 1], [0, 1], [1, 1]]] * 3))
        before = [x.copy() for x in (a, b, y)]
        self.assertEqual(
            distribution(a, b, y),
            [
                Counter({(15, 6): 1}),
                Counter({(11, 10): 3}),
                Counter({(7, 14): 3}),
                Counter({(3, 18): 1}),
            ],
        )
        self.assertSummary(
            (a, b, y, 1, 1),
            [
                record(0, 1, [9, 9], 1, 0, 1, 1),
                record(1, 3, [1, 1], 3, 0, 3, 3),
                record(2, 3, [-7, -7], 0, 0, 0, 0),
                record(3, 1, [-15, -15], 0, 0, 0, 0),
            ],
        )
        for x, original in zip((a, b, y), before, strict=True):
            np.testing.assert_array_equal(x, original)

    def test_exact_five_percent_boundary_and_one_unit_over(self):
        y = rows([[1, 0]])
        b = rows([[1, 1]])
        # A earns twice as many correct cells at k=0. Its time can be 2.1x
        # B's total time, exactly 1.05x per correct answer.
        scale = 2**110 + 13
        for extra, passed in ((-1, 1), (0, 1), (1, 0)):
            self.assertSummary(
                (y, b, y, 21 * scale + extra, 10 * scale),
                [
                    record(0, 1, [1, 1], 1, 0, passed, passed),
                    record(1, 1, [-1, -1], 0, 0, 0, 0),
                ],
            )

    def test_invariant_eight_situations_keep_binomial_multiplicities(self):
        y = np.ones((8, 1, 2), dtype=bool)
        a = rows(*([[[1, 0]]] * 8))
        b = ~a
        multiplicities = (1, 8, 28, 56, 70, 56, 28, 8, 1)
        self.assertEqual(
            distribution(a, b, y), [Counter({(8, 8): m}) for m in multiplicities]
        )
        self.assertSummary(
            (a, b, y, 21, 20),
            [record(k, m, [0, 0], 0, m, m, 0) for k, m in enumerate(multiplicities)],
        )

    def test_reject_invalid_shapes_types_and_times(self):
        valid = np.zeros((2, 1, 2), dtype=bool)
        for invalid in (
            valid.astype(int),
            valid.astype(float),
            valid.tolist(),
            valid[:1],
            valid[..., 0],
            valid[:, :, :1],
            valid.repeat(2, axis=1),
        ):
            for i in range(3):
                args = [valid] * 3
                args[i] = invalid
                with self.subTest(i=i), self.assertRaises(ValueError):
                    distribution(*args)
                with self.subTest(i=i), self.assertRaises(ValueError):
                    summarize(*args, 1, 1)
        for shape in ((0, 1, 2), (9, 1, 2), (1, 0, 2), (1, 2, 3), (1, 2), (1, 2, 2, 2)):
            wrong = np.zeros(shape, dtype=bool)
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                distribution(wrong, wrong, wrong)
        for bad in (0, -2, 1.0, True, np.int64(1), None):
            for ta, tb in ((bad, 1), (1, bad)):
                with self.subTest(ta=ta, tb=tb), self.assertRaises(ValueError):
                    summarize(valid, valid, valid, ta, tb)
