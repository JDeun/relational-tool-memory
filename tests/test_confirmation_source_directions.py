import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_directions as d


class DirectionsTest(unittest.TestCase):
    def test_wins(self):
        x = np.ones((4, 14, 3))
        x[:, 0, :2] = 0.2
        x[0, 7, 0] = 0.2
        x[1, 13, 1] = 0.2
        x[2, 1, 0] = 0.2
        x[3, 12, 1] = 0.20005
        f, w = d.gates(x)
        np.testing.assert_array_equal(f, [[1, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0]])
        self.assertEqual(w.shape, (4, 13))

    def test_recovery(self):
        rng = np.random.default_rng(611)
        grid = d.old.mirror.GRID
        pairs = np.stack(
            [rng.integers(2673, size=(64, 128)), rng.integers(257, size=(64, 128))],
            axis=-1,
        )
        rates = np.tile([0.2, 0.4], (64, 1))
        mass = np.full(2673, 1 / 2673)
        x = d.old.readout.raw_features(grid)
        x[:, 3:] = 0.0
        _, p, e = d.white.fit(x, pairs, rates)
        self.assertLess(d.recover(x, p, e, grid, pairs, mass).max(), 1e-16)
        x[:, 1:] = 0.0
        _, p, e = d.white.fit(x, pairs, rates)
        mse = d.recover(x, p, e, grid, pairs, mass)
        self.assertLess(mse[:, 0].max(), 1e-16)
        self.assertGreater(mse[:, 1:].min(), 0.4)
