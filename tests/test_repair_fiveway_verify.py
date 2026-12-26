import unittest

import numpy as np
import rtm_repair_fiveway_verify as v


class Summary(unittest.TestCase):
    def test_agreement(self):
        rng = np.random.default_rng(7296)
        for x in (rng.random((3, 5, 8, 2, 6)), np.full((3, 5, 8, 2, 6), 0.62)):
            x[..., 2] = 0.65
            v.compare(v.summary(x), v.s.summarize(x))
