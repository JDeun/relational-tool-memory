"""Cross-check stage search and its interrupted upper bound by brute force."""

import itertools
import unittest

import numpy as np
import rtm_trust_stages as s


class Stages(unittest.TestCase):
    def test_enumeration(self):
        rng = np.random.default_rng(1258)
        rules = list(itertools.product(("a", "b"), [0.0, 0.3, 0.6, 1.0]))
        for _ in range(6):
            g = rng.normal(size=(8, 4))
            x = {k: rng.integers(0, 3, g.shape) * 0.3 for k in ("a", "b")}

            def score(plan, x=x, g=g):
                choices = [
                    next((j for j, (k, v) in enumerate(plan) if x[k][i, j] >= v), 3)
                    for i in range(len(g))
                ]
                return float(g[np.arange(len(g)), choices].mean())

            optimum = max(map(score, itertools.product(rules, repeat=3)))
            rows = s.split_search(x, g)
            for row in rows:
                j = row["split"]
                self.assertAlmostEqual(
                    row["gain"],
                    max(
                        score([a] * j + [b] * (3 - j))
                        for a, b in itertools.product(rules, repeat=2)
                    ),
                )
            initial = max(rows, key=lambda r: r["gain"])["rules"]
            for limit in [1, 2, 200000]:
                result = s.search(x, g, initial, limit)
                self.assertLessEqual(result["nodes"], limit)
                self.assertAlmostEqual(score(result["rules"]), result["gain"])
                self.assertGreaterEqual(result["upper"], optimum)
                self.assertLessEqual(result["gain"], optimum + 1e-12)
                if limit == 200000:
                    self.assertTrue(result["closed"])
                    self.assertAlmostEqual(result["gain"], optimum)

    def test_ties(self):
        x = {"a": np.zeros((2, 4))}
        g = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        self.assertAlmostEqual(s.search(x, g, [("a", 1.0)] * 3)["gain"], 0.5)
