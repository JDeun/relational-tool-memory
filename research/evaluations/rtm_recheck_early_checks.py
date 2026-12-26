"""R930. Compare the full threshold partition to the original one-pass chooser."""

import unittest

import numpy as np
import rtm_recheck_early as early


class EarlyTests(unittest.TestCase):
    def test_all_boundaries_and_open_intervals(self):
        q = np.random.default_rng(93001).integers(0, 13, size=(100, 36)) / 10
        q[:, 0] = np.inf
        q[::4, 0] = 0
        rates = early.grid(q)
        result = early.decisions(q, rates)
        for s, row in zip(rates, result, strict=True):
            np.testing.assert_array_equal(row, early.p.rank(q - s))
        mid = (rates[:-1] + rates[1:]) / 2
        np.testing.assert_array_equal(early.decisions(q, mid), result[1:])
        self.assertEqual(early.sweep(q, np.zeros((len(q), 28)))["rate"], 1)

    def test_forced_second(self):
        q = np.zeros((28, 36))
        for n, (a, c) in enumerate(early.p.PAIRS):
            for node in ((-1, a), (a, c)):
                q[n, early.p.NODES.index(node)] = 1
        np.testing.assert_array_equal(
            early.decisions(q, np.array([1]))[0], np.arange(28)
        )
