import unittest

import numpy as np
from rtm_repair_memodayhardgap_score import panel


class Sensitivity(unittest.TestCase):
    def test_exact_bootstrap(self):
        x = np.arange(2 * 5 * 2 * 3 * 4).reshape(2, 5, 2, 3, 4) % 7
        point, drop, draw = panel(x, 23, 9)
        rng = np.random.default_rng(23)
        h = rng.integers(3, size=(9, 3))
        c = rng.integers(4, size=(9, 4))
        y = x[0, 0, 1] - x[0, 2, 1]
        self.assertAlmostEqual(point[0, 1, 1], y.sum() / 3)
        for j in range(4):
            self.assertAlmostEqual(
                drop[0, 1, 1, j], np.delete(y, j, axis=-1).mean() * 4
            )
        for j in range(9):
            self.assertAlmostEqual(draw[0, 1, 1, j], y[h[j]][:, c[j]].mean() * 4)
