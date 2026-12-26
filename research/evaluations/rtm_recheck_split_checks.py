"""R931. Independent brute force over a small complete price partition."""

import unittest

import numpy as np
import rtm_recheck_split as split


class SplitTests(unittest.TestCase):
    def test_all_cells(self):
        rng = np.random.default_rng(93101)
        q = rng.integers(0, 11, (40, 36)) / 8
        loss = rng.random((40, 28))
        (x, y), table = split.cells(q, loss)
        for i, a in enumerate(x):
            for j, b in enumerate(y):
                got = split.choose(q, (a, b))
                self.assertAlmostEqual(table[i, j], loss[np.arange(40), got].mean())
        fit = split.sweep(q, loss)
        self.assertAlmostEqual(fit["loss"], table.min())

    def test_ties(self):
        q = np.zeros((3, 36))
        fit = split.sweep(q, np.ones((3, 28)))
        self.assertEqual(fit["rates"], [1.0, 1.0])
        self.assertEqual(fit["gain"], 0.0)
