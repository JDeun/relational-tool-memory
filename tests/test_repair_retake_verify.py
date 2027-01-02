import unittest

import numpy as np
import rtm_repair_retake_verify as v


class Check(unittest.TestCase):
    def test_omit(self):
        rng = np.random.default_rng(7269)
        g, b = rng.random((24, 2, 84)), rng.random((24, 2, 310))
        t = v.s.evaluate(g, b, np.eye(3))
        np.testing.assert_allclose(t["delta"], v.gaps(g, b), atol=1e-12)
