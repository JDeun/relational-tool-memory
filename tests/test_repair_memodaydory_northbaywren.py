import unittest

import numpy as np
import rtm_repair_memodaydory_northbaywren as c


class Forget(unittest.TestCase):
    def test_cancel(self):
        p = np.array([[[4.0, 1.0, 1.0]]])
        post, ref, other, _ = c.infer((p, p[:, :, ::-1]), [[1], [0]])
        np.testing.assert_allclose(post, ref)
        self.assertAlmostEqual(float((post @ c.a.f.SIG)[0]), other["target"][0])

    def test_fit(self):
        for w, x, z, y in c.training(174756001, c.a.d.COEF, 1024):
            self.assertLessEqual(y, min(x, z) + 1e-12)

    def test_trial(self):
        model = c.a.c.fit(174756002)
        params = c.training(174756002, model[0], 2048)
        for k in range(8):
            c.trial(174756101 + k, k, model, params, 48)
