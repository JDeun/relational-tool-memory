import unittest

import numpy as np
import rtm_repair_memodaydory_alpineheron as a


class Test(unittest.TestCase):
    def test_split(self):
        self.assertTrue(all(max(row) < 23 and len(set(row)) == 3 for row in a.PATHS))
        self.assertEqual(len(a.base.GRID), len(a.old.GRID))
        rng = np.random.default_rng(114599001)
        data = [
            (rng.uniform(0.01, 0.12, (80, 35)), rng.uniform(0.01, 0.12, (64, 35)), None)
            for _ in range(2)
        ]
        for t in a.old.GRID[::7]:
            cost = sum(
                a.scan(a.g.reset(a.base.initial(old, t[2]), 35), l, t[:2], t[2])[2]
                for old, l, _ in data
            )
            self.assertAlmostEqual(cost, a.costs(data, t), places=10)
