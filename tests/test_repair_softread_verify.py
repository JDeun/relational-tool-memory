import unittest

import numpy as np
import rtm_repair_softread_verify as v


class Scan(unittest.TestCase):
    def test_reselect(self):
        rng = np.random.default_rng(7266)
        for scale in (0.001, 0.1):
            g = 0.5 + scale * rng.uniform(-1, 1, size=(24, 2, 310))
            g[..., 0] = 0.54
            v.compare(v.summary(g), v.score.summarize(g))
