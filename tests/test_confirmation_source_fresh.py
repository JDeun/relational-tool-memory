import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_fresh as m


class Draws(unittest.TestCase):
    def test_histogram(self):
        np.testing.assert_array_equal(
            m.aggregate(2, [1, 0, 2, 0, 1], [1, 1, 0, 1, 0]), [[0, 2], [1, 1], [1, 0]]
        )
        for a, b in [([-1], [1]), ([1], [2]), ([1.5], [0]), ([0], [])]:
            with self.assertRaises(ValueError):
                m.aggregate(2, a, b)

    def test_domain(self):
        sample = m.draw(1001, size=1024)
        np.testing.assert_array_equal(sample, m.draw(1001, size=1024))
        self.assertFalse(np.array_equal(sample, m.draw(1002, size=1024)))
        n = m.base.N[m.s.TRAIN]
        for length in m.source.TRAIN:
            self.assertEqual(sample[n == length].sum(), 1024)

    def test_shared_type(self):
        sample = m.draw(999, size=20000)
        n = m.base.N[m.s.TRAIN]
        k = m.base.K[m.s.TRAIN]
        end = sample[n == 8]
        # E[K*Y/8] is the second moment .53 of the common latent rate.
        joint = k[n == 8] @ end[:, 1] / 8 / 20000
        self.assertAlmostEqual(joint, 0.53, delta=0.018)
