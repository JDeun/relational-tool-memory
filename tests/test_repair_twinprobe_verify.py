import unittest

import numpy as np
import rtm_repair_twinprobe_verify as v


class Audit(unittest.TestCase):
    def test_summary(self):
        rng = np.random.default_rng(133)
        a, b = (rng.random((14, 8, n, 2, 85)) for n in (5, 8))
        v.compare(v.independent(a, b), v.s.summarize(a, b))
