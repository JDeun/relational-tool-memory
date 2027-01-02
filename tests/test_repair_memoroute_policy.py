import unittest

import numpy as np
import rtm_repair_memoroute_policy as p


class GateTest(unittest.TestCase):
    def test_order_blind(self):
        a = np.array([[2.0, 1.0], [1.0, 2.0]])
        b = np.array([[9.0, 10.0], [10.0, 9.0], [3.0, 3.0]])
        s, w = p.ridge(a, b)
        self.assertGreater(s[0], 0)
        np.testing.assert_allclose(s, -s[[1, 0, 2]], atol=1e-11)
        np.testing.assert_allclose(s[1], p.ridge(a, b[[1]])[0][0])
        np.testing.assert_allclose(p.ridge(a, b[::-1])[1], w)
        with self.assertRaises(ValueError):
            p.ridge(a, a * 0)

    def test_copy_and_world(self):
        h = np.empty((32, 4, 2, 2, 2))
        h[:] = [-1, 1]
        c = np.zeros((4, 2, 2))
        fixed = np.tile([1, -1], (32, 1))
        logits = np.tile([[1.0, 2.0], [2.0, 1.0]], (3, 1024, 1))
        logits[1] *= -1
        z = p.combine(logits, h, c, fixed)
        self.assertEqual(z.shape, (32, 4, 2, 2, 2, 2, 8))
        self.assertTrue((z[..., 0] == -1).all())
        self.assertTrue((z[..., 3] == -1).all())
        np.testing.assert_array_equal(z[..., 2], z[..., 4])
        np.testing.assert_array_equal(z[..., 6], z[..., 7])
        np.testing.assert_array_equal(
            z[0, 0, 0, :, :, :, 6], [[[1, 1], [1, -1]], [[-1, -1], [1, -1]]]
        )

    def test_tie(self):
        self.assertEqual(
            p.choose(np.array([-1e-12, 1e-12, -2e-12, 2e-12])).tolist(), [0, 0, -1, 1]
        )

    def test_grams(self):
        q = np.broadcast_to(np.array(["select S", "select F"]), (2, 4, 2, 2))
        self.assertTrue((np.sign(p.characters(q)) == [-1, 1]).all())
