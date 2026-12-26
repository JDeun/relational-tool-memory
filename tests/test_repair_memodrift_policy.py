import unittest

import numpy as np
import rtm_repair_memodrift_policy as p


class TestPartial(unittest.TestCase):
    def test_prefix_and_regime(self):
        r, s, v = p.generate()
        seen = v[4, :32, np.arange(64), np.arange(64) % 2].T
        x = p.predictions(s[4, :32], seen, r[4])
        y = p.predictions(s[4, :32], seen, r[0])
        np.testing.assert_array_equal(
            x[0][:, :, [0, 1, 2, 4]], y[0][:, :, [0, 1, 2, 4]]
        )
        seen[:, 32:] ^= 1
        z = p.predictions(s[4, :32], seen, r[4])
        for i in range(3):
            np.testing.assert_array_equal(x[i][:, :32], z[i][:, :32])

    def test_cochange(self):
        s = np.array([[0, 1]], np.int8)
        x = p.predictions(s, np.array([[1, 0, 0, 1]], np.int8), np.array([2] * 4))
        np.testing.assert_array_equal(x[0][0, :, 3], [[1, 0], [1, 0], [0, 1], [0, 1]])
        np.testing.assert_array_equal(x[0][..., 3, :], x[0][..., 4, :])
        np.testing.assert_array_equal(x[0][0, :, 2], [[1, 1], [1, 0], [0, 0], [0, 1]])

    def test_law(self):
        np.testing.assert_allclose(p.LAW @ p.BITS, 0.2)
        np.testing.assert_allclose(p.TRANSITION.sum(-1), 1.0)
        _r, s, v = p.generate()
        np.testing.assert_array_equal(
            v[0, :, :, 0] ^ v[0, :, :, 1],
            np.repeat((s[0, :, 0] ^ s[0, :, 1])[:, None], 64, axis=1),
        )

    def test_ambiguous(self):
        with self.assertRaises(ValueError):
            p.probe({}, [], np.zeros(1))
