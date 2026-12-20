import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_alternative_causes as m


class Opposite(unittest.TestCase):
    def test_reconstruction(self):
        rng = np.random.default_rng(5561)
        q = np.array([1e-5, 0.1, 0.9, 0.9999])
        c, d = rng.dirichlet(np.ones(4), size=(2, 4))[..., 1:]
        b = q[:, None] * c + (1 - q[:, None]) * d
        alt, errors = m.opposite(b, c, q)
        np.testing.assert_allclose(d, alt, atol=1e-11, rtol=0)
        self.assertLess(errors.max(), 1e-10)
        for x in (np.zeros_like(q), np.ones_like(q)):
            with self.assertRaises(ValueError):
                m.opposite(b, c, x)
        with self.assertRaises(ValueError):
            m.opposite(b, c * 4, q)

    def test_future_bit(self):
        steps = np.arange(8)[None, :]
        flips = np.array([[0, 1, 2, 4, 8, 16, 32, 64, 128]])
        at = np.array([[5], [6]])
        d = np.zeros((2, 2, 1, 9, 3))
        d[1, :, 0, 7, 0] = 1
        count, err = m.verify_prefix(d, at, steps, flips)
        self.assertGreater(count, 0)
        self.assertEqual(err, 0)
        d[0, :, 0, 7, 0] = 1
        with self.assertRaises(ValueError):
            m.verify_prefix(d, at, steps, flips)
