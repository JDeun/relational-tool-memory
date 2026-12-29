import unittest

import numpy as np
import rtm_repair_memodaydory_bluebaygull as f


class TestSelector(unittest.TestCase):
    def test_tie(self):
        z = np.ones((64, 12))
        z[:, 8] += 1.0e-13
        np.testing.assert_array_equal(f.pair(f.d.norm(z)), f.t.vote(z))

    def test_all(self):
        model = f.b.fit(165156001)
        for k in f.a.CASES:
            self.assertLess(f.trial(165156100 + k, k, model, 96)["error"], 2.0e-12)

    def test_mixed(self):
        rng = np.random.default_rng(165156002)
        z = rng.random((256, 12))
        z[::5, :] = 1.0
        np.testing.assert_array_equal(f.pair(f.d.norm(z)), f.t.vote(z))
