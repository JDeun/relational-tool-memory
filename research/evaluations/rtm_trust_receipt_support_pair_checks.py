"""Compare averaging sensitivities with taking maxima separately."""

import unittest

import numpy as np
import rtm_trust_receipt_support_pair as p


class TestPair(unittest.TestCase):
    def test_pair(self):
        rng = np.random.default_rng(1529)
        change = np.array([[0.0, -1.0, 3.0, 2.0, 0.0], [0.0, 1.0, -3.0, -2.0, 0.0]])
        grid = p.a.grids(change)
        q = rng.integers(-20, 21, (change.size, 5))
        c = p.r.CUT + 15
        rec = [(c, q), (c, -q)]
        cells, _ = p.r.initial(change, grid, rec)
        best, coords, trace = p.paired(change, grid, rec, cells)
        self.assertTrue(len(coords) > 0 and len(trace) == 1)
        np.testing.assert_array_equal(best, 2 * c)
        coeff = p.terms(change, grid, q, cells)
        for i, (row, col) in enumerate(coords):
            g = p.r.labels(change, grid[0][row], grid[1][col])
            np.testing.assert_array_equal(
                coeff[i], [q[g.ravel() == j].sum(0) for j in range(5)]
            )
