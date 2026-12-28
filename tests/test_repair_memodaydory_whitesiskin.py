import unittest

import numpy as np
import rtm_repair_memodaydory_whitesiskin as a


class Costs(unittest.TestCase):
    def test_scan(self):
        rng = np.random.default_rng(112999001)
        data = [
            (
                rng.uniform(0.005, 0.15, (80, 35)),
                rng.uniform(0.005, 0.15, (64, 35)),
                None,
            )
            for _ in range(3)
        ]
        for use in (False, True):
            for t in a.GRID[::6]:
                ref = sum(
                    a.scan(
                        a.reset(a.initial(p, t[2] if use else 0), 35), l, t[:2], t[2]
                    )[2]
                    for p, l, _ in data
                )
                self.assertAlmostEqual(a.costs(data, t, use), ref, places=10)
        w = a.g.links(rng)
        self.assertFalse(np.array_equal(w, a.disjoint(rng, w)))
