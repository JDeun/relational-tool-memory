import unittest

import numpy as np
import rtm_repair_memodaydory_reedharborwren as f


class TestPeer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = f.s.train(158056001, n=256, steps=(8, 8))

    def test_mixture(self):
        for k in f.q.CASES:
            result = f.trial(158056100 + k, k, self.trained, 32)
            self.assertLess(result["error"], 2e-12)
            self.assertEqual(result["scores"]["direct"], result["scores"]["memory"])

    def test_same(self):
        p, t, x = f.scene(158056201, 64, 4)
        v, _z, w, _e = f.update(f.q.Model(0.12, 0.69, 0.5), p.record(), t.record())
        np.testing.assert_allclose(w, 0.5)
        self.assertFalse(f.q.trust(x, v).any())

    def test_order(self):
        arr = np.array([0.0, 1.0, 0.5])
        np.testing.assert_array_equal(
            f.prior(arr), [[0.5, 0, 0, 0.5], [0, 0.5, 0.5, 0], [0.25, 0.25, 0.25, 0.25]]
        )
