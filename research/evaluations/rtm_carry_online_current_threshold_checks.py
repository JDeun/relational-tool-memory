"""Exhaustive cut, leave-one-out, tie, and randomized-loss checks."""

import unittest

import numpy as np
import rtm_carry_online_current_threshold_score as score

frozen = score.frozen
train = frozen.train


class Threshold(unittest.TestCase):
    def test_exclusion_and_ties(self):
        x = np.zeros((3, 9, 8))
        x[:, :, 0] = 0.2
        x[:, :, 1] = 0.3
        x[0, :, 1] = 0.5
        u = np.zeros_like(x)
        u[:, :, 1] = 0.75
        u[0, :, 1] = 1000
        table = train.grid(x, u)
        j = train.best(*table, np.array([1, 2]))
        self.assertEqual(table[0][j], 0.3)
        u.fill(0)
        table = train.grid(x, u)
        self.assertEqual(table[0][train.best(*table, np.arange(3))], train.SKIP)

    def test_exact(self):
        rng = np.random.default_rng(218101)
        x = rng.choice([0.01, 0.13, 0.18, 0.3], size=(5, 9, 8))
        u = rng.normal(size=x.shape)
        cuts, _, counts, utility = train.grid(x, u)
        for j, cut in enumerate(cuts):
            for h in range(len(x)):
                r, c = 0.0, 0.0
                for i, w in enumerate(train.WEIGHT):
                    for t, a in enumerate(x[h, i]):
                        if a >= cut:
                            r += w * u[h, i, t]
                            c += w
                            break
                self.assertAlmostEqual(utility[j, h], r)
                self.assertAlmostEqual(counts[j, h], c)

    def test_mixture(self):
        x = np.zeros((2, 9, 8))
        x[0] = 0.2
        x[1] = 0.3
        cuts, a = frozen.match(x, 0.75)
        calls = ((train.choose(x, cuts) >= 0) @ train.WEIGHT).mean(1)
        self.assertAlmostEqual(calls @ [a, 1 - a], 0.75)
        p = np.array([0.5, 0.5, 0.0, 1.0])
        self.assertAlmostEqual(score.mix(p**2, 0.5)[-1], 0.5)
        self.assertNotEqual(score.mix(p, 0.5)[-1] ** 2, 0.5)
