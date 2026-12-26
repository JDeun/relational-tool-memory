import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_cross_match as s

m = s.match


class Linkage(unittest.TestCase):
    def test_contrast_swap_and_no_marginal(self):
        a = np.arange(8.0).reshape(2, 1, 4)
        b = np.arange(8.0).reshape(1, 2, 4)
        self.assertFalse(m.contrast(a + b).any())
        product = a * b
        d = m.contrast(product)
        self.assertTrue(d.any())
        np.testing.assert_array_equal(m.contrast(product[::-1]), -d)
        np.testing.assert_array_equal(m.contrast(product[:, ::-1]), -d)
        np.testing.assert_array_equal(m.contrast(product[::-1, ::-1]), d)

    def test_bit_and_scale(self):
        x = np.zeros((1, 2, 2, 16))
        x[:, 0, :, 4] = 0.7
        x[:, :, 0, 9] = 0.3
        bit, plain, long, *off = m.direct(x)
        self.assertTrue(bit[0, 0] > 0)
        np.testing.assert_array_equal(bit, plain[..., 1::8])
        np.testing.assert_allclose(np.linalg.norm(long[:, 24:], axis=-1), 1)
        self.assertFalse(any(a.any() for a in off))
        x[:, :, 1, 9] = 0.3
        self.assertFalse(any(a.any() for a in m.direct(x)))
        x[:, 0, 1, 4] = 0.2
        with self.assertRaises(ValueError):
            m.direct(x)

    def test_exclusion_and_order(self):
        h, v, w = m.balance(np.array([10, 11, 11]))
        np.testing.assert_array_equal(v, [0, 1, 1])
        np.testing.assert_array_equal(h, [10, 11])
        np.testing.assert_array_equal(w, [1, 0.5, 0.5])
        x = np.array([1.0, 2.0, 3.0]).reshape(1, 1, 3, 1)
        a = m.moments(x, w)
        bad = m.moments(-x, w)
        b = m.solve([bad, a, a, a], 0)
        np.testing.assert_array_equal(b, m.solve([a] * 4, 0))
        pred, err = m.score(x, b)
        self.assertLess(err, 1e-12)
        self.assertTrue((pred[..., 1] == 1).all())
        empty = m.solve([np.zeros_like(a)] * 4, 0)
        self.assertEqual(
            m.score(x, empty)[0].reshape(-1, 3)[0].tolist(), [0.25, 0.5, 1.0]
        )

    def test_no_training_from_transfer(self):
        key = np.array([[i, t, h] for i in range(8) for t in range(2) for h in (0, 1)])
        rng = np.random.default_rng(5578)
        x = [rng.normal(size=(1, 3, len(key), d)) for d in m.DIMS]
        orig = s.fit(key, x)
        for z in x:
            z[:, :, (key[:, 0] >= 4) | (key[:, 1] == 1)] = 1000.0
        for a, b in zip(s.fit(key, x), orig, strict=True):
            np.testing.assert_array_equal(a, b)
