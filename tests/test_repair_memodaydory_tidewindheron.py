import unittest

import numpy as np
import rtm_repair_memodaydory_tidewindheron as h


class Corrections(unittest.TestCase):
    def test_moments(self):
        coef, _model = h.c.fit(173756001)
        w = h.g.job(173756002, 0, 128).observe()
        for arm in h.ARMS:
            for j in range(3):
                idx = np.full(256, j)
                for y in (-np.ones(256), np.ones(256)):
                    v = h.c.weights(h.channel(w, coef, arm), idx, y)
                    np.testing.assert_allclose(
                        v, h.explicit(w, coef, arm, idx, y), atol=2e-12
                    )

    def test_schedule(self):
        self.assertEqual(len(set(h.schedule())), 48)
        tr = h.c.fit(173756003)
        for arm in h.ARMS:
            self.assertEqual(len(h.exercise(h.g.job(173756004, 1, 64), tr, arm)[0]), 8)

    def test_states(self):
        tr = h.c.fit(173756005)
        for k in range(8):
            d, err = h.trial(173756101 + k, k, tr, 64)
            self.assertEqual(d["memory"], d["direct"])
            self.assertEqual(d["external"][6][1], 2 * 128 * 8 * h.g.SIZES[k // 2])
            self.assertLess(err, 2e-12)
