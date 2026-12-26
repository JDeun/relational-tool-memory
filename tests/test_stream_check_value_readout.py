import unittest

import numpy as np
import rtm_carry_online_budget_stream_check_value_readout as m


class CheckReadout(unittest.TestCase):
    def test_pair(self):
        d = np.array([[0.1, 0.1, 0.1, 0.2, 0.4, 0.3]])
        w = np.array([[0.5, 0.5, 1.0, 0.0, 0.0, 1.0]])
        z = m.split(d, w, 0.2)
        np.testing.assert_array_equal(z.sum(1), w)
        np.testing.assert_array_equal(z[0, 0], [0.5, 0.5, 0, 0, 0, 0])
        np.testing.assert_array_equal(
            m.split(d[:, ::-1], w[:, ::-1], 0.2)[:, :, ::-1], z
        )

    def test_reverse(self):
        x = np.arange(24, dtype=float)
        v = m.combine(x)
        np.testing.assert_array_equal(v[:4], x[m.A] + x[12:][m.B])
        np.testing.assert_array_equal(v[:4] + v[4:8], v[8:][m.A] + v[8:][m.B])
        self.assertEqual(v[20], 0.0)
        old = np.zeros(73)
        old[48:60] = x[:12] + x[12:]
        self.assertEqual(m.audit(x, old)[1], 0)
        with self.assertRaises(AssertionError):
            m.audit(x + 1, old)

    def test_invalid(self):
        with self.assertRaises(AssertionError):
            m.split(np.ones((1, 2)), np.ones((1, 2)), 0.1)
