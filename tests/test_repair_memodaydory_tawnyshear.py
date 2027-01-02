import unittest

import numpy as np
import rtm_repair_memodaydory_tawnyshear as a


class Shift(unittest.TestCase):
    def test_dense(self):
        rng = np.random.default_rng(113799001)
        s = rng.dirichlet(np.ones(35 * 35)).reshape(35, 35)
        for d, b in ((0.0, 0.0), (1.0, 1.0), (0.3, 0.2)):
            rows = []
            for i, row in enumerate(s):
                op = (1 - b) * np.eye(35)
                op[:, i] += b
                op[i] = d * a.OFF[i]
                op[i, i] = 1 - d
                rows.append(row @ op)
            np.testing.assert_allclose(rows, a.step(s, d, b), atol=1.0e-12)
        data = [
            (rng.uniform(0.01, 0.12, (80, 35)), rng.uniform(0.01, 0.12, (64, 35)), None)
            for _ in range(2)
        ]
        for t in a.GRID[::5]:
            cost = sum(
                a.scan(a.g.reset(a.base.initial(old, t[2]), 35), l, t[:2], t[2])[2]
                for old, l, _ in data
            )
            self.assertAlmostEqual(cost, a.costs(data, t), places=10)
