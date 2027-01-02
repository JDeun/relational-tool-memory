import unittest
from itertools import product

import numpy as np
import rtm_repair_anchortrust_score as score


class ErrorWorlds(unittest.TestCase):
    def setUp(self):
        self.x = np.array(list(product((-1, 0, 1), repeat=4)))
        self.mass = score.distributions(self.x)

    def test_structured_fault(self):
        m = self.mass
        i = np.where((self.x == [1, 1, -1, -1]).all(1))[0].item()
        np.testing.assert_array_equal(m[[1, 3, 4, 6], :, i], 0.0)
        self.assertGreater(m[2, 0, i], 0)
        self.assertAlmostEqual(m[5, 1, i], (0.9 * 4 / 7) ** 4)
        np.testing.assert_allclose(m[0], 0.75 * m[2] + 0.25 * m[3])
        np.testing.assert_allclose(m[1], m[6, ::-1])

    def test_all_silent(self):
        np.testing.assert_allclose(self.mass[:, :, 40], (3 / 7) ** 4)
        h, stop = score.src.freeze(self.x)
        grid = np.unique(h)
        out = score.evaluate(
            self.mass,
            {"h": h, "grid": grid, "stop": stop},
            np.full((len(grid), 2, 2, 13, 64), 0.5),
        )
        np.testing.assert_allclose(out["rate"], 0.5)
        np.testing.assert_allclose(out["brier"][:, 1], 0.25)
        np.testing.assert_allclose(
            out["calls"][:, 2], 2 * sum((3 / 7) ** j for j in range(4))
        )
        np.testing.assert_allclose(out["calls"][:, 5], 8.0)
        np.testing.assert_allclose(
            out["pathAccuracy"][3, [0, 2, 3, 4, 5]], 0.9 - 0.4 * (3 / 7) ** 4
        )
        self.assertAlmostEqual(out["pathAccuracy"][5, 5], 0.5)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            score.distributions(np.zeros_like(self.x))
