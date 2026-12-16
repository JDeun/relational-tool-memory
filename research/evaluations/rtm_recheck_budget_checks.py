"""R921–926 invariants for timing, counterfactual paths and held observation isolation."""

import unittest

import numpy as np
import rtm_recheck_budget_learn as learn

p = learn.policy


class BudgetTests(unittest.TestCase):
    def test_choice_never_reads_unvisited_responses(self):
        for first, second in p.PAIRS:
            visited = []

            def at(prior, j, first=first, second=second, visited=visited):
                self.assertLessEqual(j, second)
                self.assertEqual(prior, -1 if j <= first else first)
                self.assertTrue(p.active(prior, j))
                visited.append(j)
                return 1 if j in (first, second) else -1

            self.assertEqual(p.PAIRS[p.choose(at)], (first, second))
            self.assertLessEqual(len(visited), 7)
            self.assertEqual(visited, list(range(len(visited))))

    def test_forecast_margins_are_prefix_local(self):
        rng = np.random.default_rng(92101)
        x = rng.dirichlet(np.ones(12), (128, 36)).reshape(128, 36, 3, 2, 2)
        prices = p.expected(x)
        for k, v in p.margins(x, prices).items():
            choices = p.rank(v)
            for i, idx in enumerate(choices):
                a, c = p.PAIRS[idx]
                alt = x[i : i + 1].copy()
                for j, (prev, step) in enumerate(p.NODES):
                    if step > c or prev != (-1 if step <= a else a):
                        alt[0, j] = x[(i + 1) % 128, j]
                self.assertEqual(p.rank(p.margins(alt, prices)[k])[0], idx)

    def test_uniform_continuation_exhaustive(self):
        loss = np.arange(28, dtype=float)[None, :]
        advantage = learn.advantage(loss)
        self.assertEqual(advantage.shape, (1, 27))
        for n, node in enumerate(learn.ACTIVE):
            first, j = p.NODES[node]
            prefix = set() if first < 0 else {first}
            take, wait = [], []
            for i, pair in enumerate(p.PAIRS):
                if set(pair) & set(range(j)) == prefix:
                    (take if j in pair else wait).append(i)
            self.assertAlmostEqual(advantage[0, n], np.mean(wait) - np.mean(take))
        np.testing.assert_allclose(learn.advantage(loss + 10), advantage, atol=1e-12)

    def test_joint_invariance_and_information_value(self):
        law = np.full((1, 1, 3, 2, 2), 1 / 12)
        self.assertAlmostEqual(p.metrics(law)["value"].item(), 0.0)
        self.assertAlmostEqual(p.metrics(law)["cause"].item(), 0.0)
        start = learn.encode(law)
        np.testing.assert_allclose(start[..., :8], start[..., 8:], atol=1e-12)
        linked = np.zeros_like(law)
        linked[..., 0, 0, 0] = linked[..., 1, 1, 1] = 0.5
        self.assertAlmostEqual(p.metrics(linked)["value"].item(), 0.25)
        self.assertAlmostEqual(p.metrics(linked)["cause"].item(), 0.5)
        self.assertEqual(learn.encode(linked).shape, (1, 1, 16))

    def test_stop_price_exact_for_deterministic_rewards(self):
        rewards = np.array([0.2, 0.5, 0.1, 0.3, 0.01, 0.6, 0.04, 0.12])
        price = p.opportunity(np.tile(rewards, (128, 1)))
        idx = p.choose(lambda prior, j: rewards[j] - price[j, 2 if prior == -1 else 1])
        self.assertEqual(p.PAIRS[idx], (1, 5))
