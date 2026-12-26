"""Synthetic checks of the randomized budget frontier and its dual certificate."""

import unittest
from fractions import Fraction
from itertools import combinations

import numpy as np
from rtm_repair_orderprobe_frontier import best


def brute(loss, reward, budget):
    """Enumerate feasible vertices and exact intersections with the budget line."""
    x = [Fraction(float(v)) for v in loss]
    y = [Fraction(float(v)) for v in reward]
    cap = Fraction(float(budget))
    candidates = [y[i] for i, v in enumerate(x) if v <= cap]
    for i, j in combinations(range(len(x)), 2):
        if min(x[i], x[j]) < cap < max(x[i], x[j]):
            candidates.append(
                ((x[j] - cap) * y[i] + (cap - x[i]) * y[j]) / (x[j] - x[i])
            )
    return float(max(candidates))


class FrontierTest(unittest.TestCase):
    def check_solution(self, loss, reward, budget):
        x = np.asarray(loss, dtype=float)
        y = np.asarray(reward, dtype=float)
        expected = brute(x, y, budget)
        score, i, j, alpha, price = best(x.copy(), y.copy(), budget)
        self.assertTrue(np.isfinite([score, alpha, price]).all())
        for index in (i, j):
            self.assertIsInstance(index, (int, np.integer))
            self.assertTrue(0 <= index < len(x))
        self.assertTrue(0 <= alpha <= 1)
        self.assertGreaterEqual(price, 0)
        used = (1 - alpha) * x[i] + alpha * x[j]
        earned = (1 - alpha) * y[i] + alpha * y[j]
        dual = np.max(y - price * x) + price * budget
        self.assertLessEqual(used, budget + 1e-12)
        self.assertAlmostEqual(earned, expected, delta=1e-11)
        self.assertAlmostEqual(score, expected, delta=1e-11)
        self.assertAlmostEqual(dual, score, delta=1e-11)
        self.assertAlmostEqual(price * (budget - used), 0, delta=1e-11)
        return i, j, alpha, price

    def test_skip_dominated_points_and_mix_nonadjacent_entries(self):
        # The only optimal supports are (0, -2) and (4, 6).
        i, j, alpha, price = self.check_solution([4, 1, 0, 2, 3], [6, -1, -2, 1, 0], 1)
        self.assertEqual({i, j}, {0, 2})
        self.assertAlmostEqual(alpha if j == 0 else 1 - alpha, 0.25)
        self.assertAlmostEqual(price, 2)

    def test_zero_and_slack_budgets_ties_and_duplicate_losses(self):
        for x, y in (
            ([0], [-3]),
            ([0, 0, 0], [0, 0, 0]),
            ([0, 0, 0], [-2, -1, -1]),
            ([0, 0, 1, 1, 3], [-1, 0, 3, 4, 4]),
            ([0, 1, 2, 3], [-1, 0, 1, 2]),
            ([0, 1, 3, 2], [4, 3, -5, 1]),
            ([1, 0, 2, 3], [0, 0, 0, 0]),
        ):
            for budget in (0, 0.125, 1, 1.5, 2, 3, 8):
                with self.subTest(loss=x, reward=y, budget=budget):
                    self.check_solution(x, y, budget)

    def test_random_small_frontiers(self):
        rng = np.random.default_rng(664299)
        for repeat in range(80):
            n = int(rng.integers(2, 10))
            if repeat % 2:
                x = rng.integers(0, 7, n) / 8
                y = rng.integers(-3, 6, n) / 8
            else:
                x, y = rng.random((2, n))
            x[rng.integers(n)] = 0
            for budget in (0.0, float(rng.choice(x)), float(rng.random()), 1.5):
                with self.subTest(repeat=repeat, budget=budget):
                    self.check_solution(x, y, budget)
