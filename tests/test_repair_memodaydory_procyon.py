import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_procyon as p


class ProcyonTests(unittest.TestCase):
    def test_integrated_switch_patterns(self):
        self.assertEqual(p.weights(Q(1, 2), 2), (Q(3, 8), Q(1, 8), Q(3, 8)))
        self.assertEqual(p.weights(8, 2), (Q(9, 34), Q(4, 17), Q(9, 34)))

    def test_count_switches(self):
        self.assertEqual(p.counts((1, 0)), [(49, 37 * 13), (37, 49 * 13)])

    def test_two_steps_independent(self):
        data, mass = p.cases(2)
        for pair, (x, y), _ in data:
            self.assertEqual(pair[0], pair[1])
            self.assertEqual(pair[0][0] * y, pair[0][1] * x)
        self.assertEqual(sum(sum(row[0][0]) for row in data), mass)

    def test_pool_before_normalization(self):
        x, y = p.mixture(((8, 2), (1, 1)), 1, 2)
        self.assertEqual(Q(x, x + y), Q(3, 4))

    def test_tie_prefers_lower_prior(self):
        result = p.select([{"A": Q(1), "B": Q(0)}, {"A": Q(0), "B": Q(1)}])
        self.assertEqual(result["best_index"], 0)
        self.assertEqual(result["lower_bound"], 0)

    def test_regret_sandwich(self):
        result = p.select(
            [
                {"A": Q(1), "B": Q(0)},
                {"A": Q(1, 3), "B": Q(1, 3)},
                {"A": Q(0), "B": Q(1)},
            ]
        )
        self.assertEqual(result["best_prior_A"], Q(1, 2))
        self.assertEqual(result["lower_bound"], Q(1, 3))
        self.assertEqual(result["gap"], 0)
