import unittest

import numpy as np
import rtm_repair_apibalance_verify as v


class Confirm(unittest.TestCase):
    def test_rebuild(self):
        rng = np.random.default_rng(7434)
        d = v.p.prior.assign()
        d["margin"] = rng.integers(0, 7, (2, 2, 16, 32)).astype(float)
        d["low"] = v.p.prior.choose(d["margin"], d["tie"])
        z = v.p.schedule(d)
        y = rng.integers(0, 3, (2, 2, 16, 32, 5)) * 0.5
        r = v.s.scoring(y, z["language"], np.array([1.0]))
        r["scores"] = y
        v.compare(v.rebuild(d, z, r), v.s.evaluate(z, r))
        z["selected"][0, 0, 0] = False
        with self.assertRaises(ValueError):
            v.rebuild(d, z, r)
