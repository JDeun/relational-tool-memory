import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_threshold as f


class TestCut(unittest.TestCase):
    def test_exact(self):
        gen = np.random.default_rng(5495)
        for i in range(30):
            x = gen.integers(-5, 6, 20)
            y = gen.integers(-2, 3, 20).astype(float)
            options = [
                (None, 0.0),
                *(
                    (float(v), float(y[x >= v].sum()))
                    for v in sorted(set(x), reverse=True)
                ),
            ]
            self.assertEqual(f.best(x, y), max(options, key=lambda v: v[1]))

    def test_ties(self):
        self.assertEqual(f.best(np.ones(3), np.array([20.0, -10, -10])), (None, 0.0))

    def test_no_leak(self):
        groups = [[(np.ones(5) * i, None, np.ones((2, 5, 4, 4)))] for i in range(4)]
        before = f.fit(groups, 1)
        groups[1][0][2][:] = np.nan
        self.assertEqual(f.fit(groups, 1), before)
        with self.assertRaises(ValueError):
            f.fit(groups, 2)
