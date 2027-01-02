"""R1376–77. Check support, disjoint selection and sum of exact extrema."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_disjoint as study


class SelectionChecks(unittest.TestCase):
    def test_candidates(self):
        rows = [[str(i), str(i // 2 + 20)] for i in range(16)]
        flags = np.arange(16) % 2 == 0
        pairs = np.arange(16).reshape(8, 2)
        choices, pick = study.options(pairs, flags, rows)
        self.assertEqual(choices.shape, (70, 8))
        self.assertEqual(flags[pick].sum(), 4)
        self.assertEqual(len({v for i in pick for v in rows[i]}), 16)
        mirror = study.options(pairs[:, ::-1], flags, rows)[1]
        np.testing.assert_array_equal(pick, mirror)
        bad, none = study.options(pairs, np.zeros(16, bool), rows)
        self.assertFalse(len(bad))
        self.assertIsNone(none)

    def test_extremes(self):
        gain = np.random.default_rng(137601).normal(size=12)
        allowed = [np.array([[0, 1], [2, 3]]), np.array([[4, 5], [6, 7], [7, 8]])]
        out = study.interval(gain, allowed, [allowed[0][1], allowed[1][2]])
        exact = np.array([gain[np.stack(ids)].mean() for ids in product(*allowed)])
        for name, value in (
            ("min", exact.min()),
            ("max", exact.max()),
            ("expected", exact.mean()),
            ("fixed", exact[-1]),
        ):
            self.assertAlmostEqual(out[name], value)
