import unittest

import numpy as np
import rtm_repair_memodaydory_steelmartin as t


class Mixture(unittest.TestCase):
    def test_calibration(self):
        rng = np.random.default_rng(87118)
        w = rng.random((8, 8))
        p = t.mix(t.g.norm(w), 0.17)
        np.testing.assert_allclose(p.sum(1), 1.0)
        self.assertFalse(np.allclose(p, t.g.norm(t.mix(w, 0.17))))
        np.testing.assert_array_equal(t.FLIP[t.FLIP], np.arange(8))
        np.testing.assert_array_equal(t.g.SIG[t.FLIP, :2], t.g.SIG[:, :2])
