import unittest
from itertools import product

from rtm_overlap_regret import contrast, evaluate, score_two, tree


class RegretTest(unittest.TestCase):
    def setUp(self):
        self.hits = [(0, x, y) for x, y in product(range(2), repeat=2)]
        self.labels = [0, 1, 2, 3]
        self.weights = [1, 1, 1, 1]
        self.table = tree(self.hits, self.weights, self.labels)

    def test_scores(self):
        def rows(i, j):
            return [[0, n, i, row[i], j, row[j], 0] for n, row in enumerate(self.hits)]

        data, _ = evaluate(
            rows(0, 1), self.weights, self.labels, self.table, self.table
        )
        self.assertEqual(
            [data[k] for k in ("first_cost", "second_cost", "decision_cost")], [2, 0, 1]
        )
        data, _ = evaluate(
            rows(1, 0), self.weights, self.labels, self.table, self.table
        )
        self.assertEqual(
            [data[k] for k in ("first_cost", "second_cost", "decision_cost")], [0, 2, 1]
        )
        data, _ = evaluate(
            rows(1, 2), self.weights, self.labels, self.table, self.table
        )
        self.assertEqual(
            [data[k] for k in ("first_cost", "second_cost", "decision_cost")], [0, 0, 3]
        )

    def test_tie(self):
        _, dec = score_two(self.hits, [1, 1, 2, 3], self.labels, 0, 1)
        self.assertEqual(dec, {(0, 0): 0, (0, 1): 3})

    def test_paired(self):
        a = [[0, n, 1, x, 2, y, n] for n, (_, x, y) in enumerate(self.hits)]
        b = [r[:-1] + [0] for r in a]
        diff = contrast(a, list(reversed(b)), self.weights, self.labels)
        self.assertEqual(diff["gain"], 3)
        self.assertEqual(diff["loss"], 0)
        data, same = evaluate(a, self.weights, self.labels, self.table, self.table)
        self.assertTrue(same)
        self.assertEqual(data["same_tests_direct"], 4)
