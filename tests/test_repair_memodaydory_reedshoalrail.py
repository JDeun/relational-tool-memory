import unittest

import numpy as np
import rtm_repair_memodaydory_reedshoalrail as x


class TestContext(unittest.TestCase):
    def test_involution(self):
        r = np.arange(45).reshape(5, 9)
        b = np.arange(5) % 2 == 0
        np.testing.assert_array_equal(x.exchange(x.exchange(r, b), b), r)

    def test_static(self):
        r = x.d.OLD.ravel()
        tags = np.zeros((9, 18), bool)
        like = np.random.default_rng(152746001).uniform(0.1, 2, size=(8, 18, 9))
        w = np.array([0.28, 0.41, 0.31])
        v, state = x.recurrent(like, tags, r, w)
        y, _, a, b = x.read(x.factors(like, tags, r), tags[-1], r, w)
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(v, y)
        np.testing.assert_allclose(state.sum(1), 1)

    def test_neutral_tags(self):
        r = x.d.OLD.ravel()
        rng = np.random.default_rng(152746002)
        tags = rng.random((9, 43)) < 0.5
        q = rng.random((8, 43, 9))
        w = np.array([0.49, 0.49, 0.02])
        a, _ = x.recurrent(q, tags, r, w)
        b, _ = x.recurrent(q, ~tags, r, w)
        np.testing.assert_allclose(a, b)

    def test_mixture(self):
        m, _, trace = x.fit(152746003, n=128)
        self.assertEqual(len(trace), 33)
        self.assertAlmostEqual(m.weight.sum(), 1)
        for k in x.m.CASES:
            z = x.trial(152746010 + k, k, m, n=64)
            self.assertEqual(
                z["scores"]["memory"]["hits"], z["scores"]["direct"]["hits"]
            )
