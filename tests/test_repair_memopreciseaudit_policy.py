import unittest

import numpy as np
import rtm_repair_memopreciseaudit_policy as p


class Tests(unittest.TestCase):
    def test_ties(self):
        x = p.branches(3, 3, 3)
        np.testing.assert_array_equal(x[0, 0], [1, 0])
        np.testing.assert_array_equal(x[1, 1:], [[0, 0.5], [0.5, 0]])
        np.testing.assert_array_equal(x[4, 0], [0.5, 0.5])

    def test_audits(self):
        x = p.branches(6, 1, 2)
        self.assertEqual(x[0, 1, 1], 1)
        self.assertEqual(x[4, 1, 0], 1)
        self.assertEqual(x[3, 1, 0], 1)
        self.assertEqual(p.branches(0, 2, 5)[4, 0, 1], 1)
        with self.assertRaises(ValueError):
            p.branches(13, 0, 0)

    def test_mass(self):
        x = p.policy()["action"]
        np.testing.assert_allclose(x[:, :, 1, 1:].sum((-1, -2)), 1)
        np.testing.assert_allclose(x[:, :, 2, 0, 0], 1)
        np.testing.assert_allclose(x[:, :, 0].sum(-1), x[:, :, 4].sum(-1))
