"""Boundary checks for the necessary accuracy and budget conditions."""

import unittest

import numpy as np
from rtm_repair_memodaycurve_scan import scan
from rtm_repair_memodaycurve_score import conditions, curve, thresholds
from rtm_repair_memodaycurve_verify import gates


class Curve(unittest.TestCase):
    def test_boundaries(self):
        at = np.array([153, 20000, 10000, 19508, 9754, 19508, 9754])
        fixed = np.array([192, 20491, 10245, 20000, 10000, 20000, 10000])
        for col in range(7):
            table = np.stack([at, at, fixed])
            table[1, col] += 1 if col not in (1, 2) else -1
            observed = conditions(table)
            np.testing.assert_array_equal(observed, gates(table))
            np.testing.assert_array_equal(observed[:, 2], [True, False, False])

    def test_global_ties(self):
        rng = np.random.default_rng(862101)
        values = [rng.integers(-5, 5, size=(3, 256)) / 10, rng.random((3, 256))]
        cuts = thresholds(values)
        peer = np.arange(256) ^ 2
        a, b = rng.random((2, 3, 256, 32)) < 0.5
        for v in values:
            c, counts = scan(v, a, b, peer)
            np.testing.assert_array_equal(
                curve(v, a, b, peer, cuts), counts[np.searchsorted(-c[:-1], -cuts)]
            )
