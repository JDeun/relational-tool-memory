import unittest
from fractions import Fraction as F

import numpy as np
import rtm_rounding_interventions as trial


class TestRoundingDesign(unittest.TestCase):
    def test_three_modes(self):
        x = np.array([[1, 1], [1, 0], [0, 0]])
        probes, depth, _first, fixed = trial.design(x)
        self.assertEqual(depth, 2)
        self.assertEqual(len(fixed), 2)
        costs = trial.solve(x, probes, [F(1, 3)] * 3, F(0))
        self.assertEqual(costs[1][0], F(1, 3))
        self.assertEqual(costs[2][0], 0)
        self.assertEqual(costs[2][1], F(5, 3))

    def test_early_exit_and_indistinguishability(self):
        bad = np.array([[0, 1], [0, 1]])
        with self.assertRaises(ValueError):
            trial.design(bad)
        x = np.array([[0], [1]])
        self.assertTrue(
            all(a[2] == -1 for a in trial.solve(x, (0,), [F(99, 100), F(1, 100)]))
        )

    def test_native_responses(self):
        self.assertEqual(trial.observe("ROUND_CEILING", "-1.2"), ("-1", 0))
        self.assertEqual(trial.observe("ROUND_FLOOR", "-1.2"), ("-2", 1))
        self.assertEqual(trial.observe("ROUND_HALF_EVEN", "-0.5"), ("-0", 0))


class TestIndependentCertificate(unittest.TestCase):
    def test_every_triple_and_explicit_tree(self):
        from itertools import combinations

        _, bits = trial.table()

        def distinct(names):
            return len({tuple(line[i] for i in names) for line in bits})

        self.assertEqual(
            max(distinct(subset) for subset in combinations(range(24), 3)), 7
        )
        self.assertEqual(
            distinct([trial.INPUTS.index(x) for x in ("0.2", "0.5", "1.8", "-1.5")]), 8
        )

        def decode(line):
            def response(x):
                return line[trial.INPUTS.index(x)]

            if response("0.5"):
                if response("1.2"):
                    return "ROUND_UP" if response("-0.2") else "ROUND_CEILING"
                return "ROUND_05UP" if response("0.2") else "ROUND_HALF_UP"
            if response("0.8"):
                return "ROUND_HALF_EVEN" if response("1.5") else "ROUND_HALF_DOWN"
            return "ROUND_FLOOR" if response("-0.2") else "ROUND_DOWN"

        self.assertEqual(tuple(map(decode, bits)), trial.MODES)
