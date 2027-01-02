"""Check evidence anchors across answer changes, withdrawal and renewal."""

import unittest

import numpy as np
import rtm_trust_receipt_anchor as a


class AnchorTests(unittest.TestCase):
    def test_updates(self):
        z = np.array([[3.0, 7.0, 9.0, 6.0, -2.0, 3.0, 4.0, 7.0]])
        ops = np.array([[0, 1, 0, 0, -1, 0, 1, 0]])
        expected = np.tanh([[0.0, 0.0, 2.0, -1.0, 0.0, 0.0, 0.0, 3.0]])
        np.testing.assert_array_equal(a.streaming(z, ops), expected)
        np.testing.assert_array_equal(a.streaming(-z, ops), -expected)
        np.testing.assert_array_equal(a.streaming(z + 300.0, ops), expected)

    def test_prefix(self):
        gen = np.random.default_rng(1519)
        z = gen.normal(size=(64, 64))
        t = np.arange(64)
        ops = np.eye(64)
        v = a.anchored(z, t)
        np.testing.assert_allclose(a.streaming(z, ops), v, atol=1e-13, rtol=0.0)
        np.testing.assert_array_equal(v[t, t], np.zeros(64))
        z[:, 20:] = 0
        np.testing.assert_array_equal(v[:, :20], a.anchored(z, t)[:, :20])
