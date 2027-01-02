import itertools
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_switch as m


class Switch(unittest.TestCase):
    def test_against_exhaustive(self):
        rng = np.random.default_rng(547701)
        x = rng.normal(size=(4, 6, 3))
        s = np.array([[1, 5], [2, 4], [1, 3], [4, 5]])
        y = m.bounds(x, s)
        for i, z in enumerate(x):
            best = np.full(6, -np.inf)
            for path in itertools.product(range(3), repeat=6):
                changes = np.flatnonzero(np.diff(path)) + 1
                n = len(changes)
                allow = [
                    n == 0,
                    np.isin(changes, s[i]).all(),
                    n <= 1,
                    n <= 2,
                    n <= 4,
                    True,
                ]
                best[allow] = np.maximum(best[allow], z[np.arange(6), path].mean())
            np.testing.assert_allclose(best, y[i], atol=1e-14, rtol=0)

    def test_boundary(self):
        x = np.eye(5)[None]
        y = m.bounds(x, np.array([[2, 4]]))
        np.testing.assert_allclose(y[0], [0.2, 0.6, 0.4, 0.6, 1.0, 1.0])
        with self.assertRaises(ValueError):
            m.bounds(x, np.array([[3, 3]]))

    def test_equal_menus(self):
        self.assertEqual(len({i for v in m.SETS.values() for i in v}), 9)
        self.assertNotIn(20, itertools.chain.from_iterable(m.SETS.values()))
