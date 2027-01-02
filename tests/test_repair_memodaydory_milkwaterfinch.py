import unittest

import numpy as np
import rtm_repair_memodaydory_milkwaterfinch as f


class Weight(unittest.TestCase):
    def test_upper(self):
        w = f.d.Joint(169156001, 5, 60).observe()
        v = f.weighted(w, 24)
        r = f.d.channels(w)
        self.assertAlmostEqual(f.expected(w, v, r, r, np.full(120, 3)), (1 - w.u).sum())

    def test_new(self):
        par, _, _ = f.e.train(169156002)
        L, (_n, _b, _s, t, v) = f.calibrate(169156003, par, 48)
        self.assertGreaterEqual(v + 1e-10, t)
        for k in range(8):
            f.trial(169156010 + k, k, par, L, 36)

    def test_unit(self):
        w = f.d.Joint(169156004, 2, 8).observe()
        np.testing.assert_allclose(f.weighted(w, 1.0).u, w.u)
