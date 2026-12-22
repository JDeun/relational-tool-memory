import unittest

import numpy as np
import rtm_repair_memopairvalue_policy as p


class TestAdaptive(unittest.TestCase):
    def test_values(self):
        # A known state gives no reason to inspect twice for a shared transition.
        b = np.zeros((1, 3, 4))
        b[0, 2, 0] = 1.0
        v = p.values(b, p.advance(b))
        self.assertGreater(v[0, 0], v[0, 1])
        b[0, 2, :2] = 0.5
        v = p.values(b, p.advance(b))
        self.assertLess(v[0, 0], v[0, 1])

    def test_counterfactual(self):
        a = np.array(list(np.ndindex(*([2] * 8))), np.int8).reshape(-1, 4, 2)
        start = np.zeros((len(a), 2), np.int8)
        x, d, z, v = p.compare(start, a)
        b = a.copy()
        b[:, 0, 1] ^= 1
        b[:, 1:] ^= 1
        y, e, _w, m = p.compare(start, b)
        np.testing.assert_array_equal(d[:, 0], e[:, 0])
        np.testing.assert_array_equal(v[:, 0], m[:, 0])
        np.testing.assert_array_equal(x[~d[:, 0, 0], 0, 0], y[~d[:, 0, 0], 0, 0])
        self.assertTrue(d[:, 0, 3].all() and not d[:, 0, 4].any())
        self.assertTrue((z[:, 1::2, 3] == -1).all())

    def test_hidden(self):
        a = np.array(list(np.ndindex(*([2] * 8))), np.int8).reshape(-1, 4, 2)
        start = np.zeros((len(a), 2), np.int8)
        x, obs, v = p.active(start, a)
        b = np.where(obs < 0, 1 - a, a)
        y, obs2, v2 = p.active(start, b)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(obs, obs2)
        np.testing.assert_allclose(v, v2)

    def test_odd(self):
        with self.assertRaises(ValueError):
            p.active(np.zeros((1, 2)), np.zeros((1, 3, 2)))
