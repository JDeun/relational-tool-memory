"""Enumerate all sign triples, including abstention and unanimity."""

import itertools
import unittest

import numpy as np
import rtm_carry_delivery_reliability_coverage as test


class CoverageChecks(unittest.TestCase):
    def test_all_sign_patterns(self):
        triples = list(itertools.product([-1, 0, 1], repeat=3))
        s = np.array(triples).T
        z = 0.25
        for a, b in ((0.1, 0.8), (0.8, 0.1), (0.5, 0.5)):
            p = a + z * (b - a)
            state = np.broadcast_to([z, a, b], (len(triples), 3))
            for y in (0, 1):
                r = test.direction(s, np.full(len(triples), p), state, y)

                def gain(k, p=p, y=y, a=a, b=b):
                    q = z * np.exp(k) / (1 - z + z * np.exp(k))
                    return (p - y) ** 2 - (a + q * (b - a) - y) ** 2

                for i, t in enumerate(triples):
                    actual = max([0.0] + [gain(k) for k in t])
                    rev = max([0.0] + [gain(-k) for k in t])
                    self.assertAlmostEqual(r["oracle"][i], actual)
                    self.assertAlmostEqual(r["symmetric"][i], (actual + rev) / 2)
                    self.assertAlmostEqual(
                        r["bidirectional"][i], actual if 1 in t and -1 in t else 0.0
                    )
                    self.assertAlmostEqual(
                        r["allAgree"][i], gain(t[0]) if len(set(t)) == 1 else 0.0
                    )
