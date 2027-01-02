import unittest

import numpy as np
import rtm_repair_memodaydory_shallowswift as t


class Calibration(unittest.TestCase):
    def test_weights(self):
        rng = np.random.default_rng(88456)
        m = t.c.fit(rng, 64)
        for i in range(3):
            p = t.calibrate(rng, m, i)
            np.testing.assert_allclose(p[0], np.ones(3) / 3)
            np.testing.assert_allclose(p.sum(1), 1)

    def test_same_conditions(self):
        m = t.c.fit(np.random.default_rng(88457), 32)
        a, b = [t.data(np.random.default_rng(88458), m, i, 16)[2] for i in (0, 1)]
        np.testing.assert_allclose(a, b[[1, 0, 2]])
