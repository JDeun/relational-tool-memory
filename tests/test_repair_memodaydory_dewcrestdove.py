import unittest

import numpy as np
import rtm_repair_memodaydory_dewcrestdove as d


class TestDistribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, cls.sel, _ = d.train(156456001, 64)

    def test_controls(self):
        self.assertEqual(self.sel[1][0], 0.0)
        self.assertEqual(self.sel[2][1], 0.0)
        for model in self.models:
            r = model.base.prior
            self.assertAlmostEqual(r.sum(), 1.0)
            np.testing.assert_allclose(r, r.T)

    def test_all(self):
        for k in d.m.CASES:
            q = d.trial(156456100 + k, k, self.models, 32)
            self.assertLess(q["error"], 2e-12)

    def test_orbit(self):
        r = np.array([0, 0, 0.5, 0, 0, 0, 0.5, 0, 0])
        rng = np.random.default_rng(156456201)
        p, _ = d.z.session(rng.random((8, 64, 9)), rng.random((8, 64)) < 0.5, r, 0.01)
        np.testing.assert_allclose(p[:, 2], p[:, 3])
