"""Reference checks for one-lookup upper bounds."""

import itertools
import unittest

import numpy as np
import rtm_link_max as m


class OracleTests(unittest.TestCase):
    def test_exact_enumeration(self):
        rng = np.random.default_rng(1198)
        for _ in range(12):
            prob = rng.dirichlet(np.ones(5))
            values = rng.integers(-5, 5, (4, 5)) / 10
            exact = 0.0
            for draw in itertools.product(range(5), repeat=4):
                k = np.array(draw)
                exact += max(0, values[np.arange(4), k].max()) * prob[k].prod()
            self.assertAlmostEqual(exact, m.maximum(values, prob), places=13)

    def test_known_probabilities(self):
        rng = np.random.default_rng(11980)
        q, u, v = rng.random((3, 4, 16))
        d = m.diagnostic(q, u, v, u + (v - u) * q)
        for k in ("one", "four", "forced"):
            self.assertAlmostEqual(d["task_" + k], d["restore_" + k])
        self.assertGreater(d["task_four"], d["task_one"])
        self.assertAlmostEqual(d["task_forced"], d["task_four"])

    def test_avoidance(self):
        z = np.zeros((4, 16))
        self.assertTrue(all(v == 0 for v in m.diagnostic(z, z, z + 1, z).values()))
        self.assertEqual(m.maximum(-np.ones((4, 2)), np.full(2, 0.5)), 0)
