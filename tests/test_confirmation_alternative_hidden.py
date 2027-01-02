import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_alternative_hidden as m


class Alternative(unittest.TestCase):
    def test_preserve_pairs(self):
        table = np.zeros((5, 3, 2, 8))
        table[:, :, :, 3] = np.arange(3)[:, None]
        idx = np.array([[0, 0], [1, 2]])
        prior = np.array([0, 0, 1])
        c = table[0, prior].copy()
        c[:, 0, 4] = [0.1, 0.2, 0.3]
        d = np.zeros((2, 2, 3))
        d[0, 1, 2] = 0.1
        ref = c.copy()
        (inv, origin, new), matched = m.pairs(table, (idx, prior, c), d)
        self.assertEqual(len(matched), 4)
        np.testing.assert_array_equal(c, ref)
        np.testing.assert_array_equal(origin[inv], prior[idx])
        np.testing.assert_array_equal(new[inv][..., 0, 4:7], d)
        np.testing.assert_array_equal(new[inv][..., 1, :], c[idx][..., 1, :])

    def test_limits(self):
        with self.assertRaises(ValueError):
            m.path(8)
