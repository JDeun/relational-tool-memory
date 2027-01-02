"""R1848. Exhaust all binary histories with and without an informative receipt."""

import itertools
import unittest

import numpy as np
import rtm_trust_analog_visibility as vis


class Visibility(unittest.TestCase):
    def test_bound(self):
        for bits in itertools.product((0, 1), repeat=4):
            a = np.zeros(4, int)
            b = np.array(bits)
            first = bits.index(1) if 1 in bits else 64
            for t in range(4):
                status = vis.timing(first, t)
                for rate in (0.0, 0.1, 0.5):
                    masses = {}
                    for i, obs in enumerate((a, b)):
                        for flip, prob in enumerate((1 - rate, rate)):
                            k = tuple(obs[:t]) + (obs[t] ^ flip,)
                            masses.setdefault(k, np.zeros(2))[i] += 0.5 * prob
                    acc = sum(max(v) for v in masses.values())
                    loss = sum(np.prod(v) / v.sum() for v in masses.values() if v.sum())
                    bound = vis.limit([status], rate)
                    self.assertAlmostEqual(acc, bound["accuracy"])
                    self.assertAlmostEqual(loss, bound["brier"])
