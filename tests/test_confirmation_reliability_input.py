import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_reliability_input as m


class ReliabilityInput(unittest.TestCase):
    def test_visible_bits_and_counts(self):
        a = m.record(1, 16, 13)
        e, r, q = m.BITS.T
        np.testing.assert_array_equal(a[:, ::2, 0], a[:, 1::2, 0])
        np.testing.assert_array_equal(a[0, ::2], a[0, 1::2])
        np.testing.assert_array_equal(a[1, :, 0, 4], 0.25 + 0.5 * e)
        np.testing.assert_array_equal(a[0, :, 1, 1], 2 * r - 1)
        np.testing.assert_array_equal(a[1, :, 1, 2], 2 * q - 1)
        np.testing.assert_array_equal(a[..., 1, 4], 13 / 16)
        np.testing.assert_array_equal(a[..., 1, 5], 3 / 16)
        np.testing.assert_array_equal(a[..., 1, 6], 1)
        np.testing.assert_array_equal(a[2, :, 1, 2], 1 - 2 * q)
        np.testing.assert_array_equal(a[3], a[1])

    def test_isolated_ablations(self):
        a = m.record(1, 4, 3)
        b = m.record(0, 4, 3)
        c = m.record(1, 0, 0)
        self.assertEqual(np.unique(np.nonzero(a != b)[-1]).tolist(), [6])
        self.assertEqual(np.unique(np.nonzero(a != c)[-1]).tolist(), [4, 5])
        self.assertFalse(set(m.TEST) & set(m.TRAIN))
        self.assertEqual(len(m.KEYS), 74)
        with self.assertRaises(ValueError):
            m.record(0, 3, 4)
