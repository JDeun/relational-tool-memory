import unittest

import numpy as np
import rtm_repair_fitcase_verify as v


class Audit(unittest.TestCase):
    def test_all_columns(self):
        rng = np.random.default_rng(7293)
        for k in (0, 1):
            g = rng.uniform(size=(8, 2, 498))
            b = rng.uniform(size=(8, 2, 2))
            g[:, :, 0] = 0.7
            ok = np.array([True, bool(k)])
            v.compare(v.s.summarize(g, b, ok), v.recompute(g, b, ok))
