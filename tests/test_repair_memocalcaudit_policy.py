import unittest

import numpy as np
import rtm_repair_memocalcaudit_policy as p


class Estimate(unittest.TestCase):
    def test_mixture(self):
        a = p.policy(p.prior.scores())["accept"]
        self.assertEqual(a.shape, (2, 2, 5, 8))
        np.testing.assert_allclose(
            a[0, ..., [2, 4, 5, 6, 7]], a[1, ..., [2, 4, 5, 6, 7]]
        )
        np.testing.assert_array_equal(a[0, 1, :, 5], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(a[:, 0, :, 5], 0)
        np.testing.assert_allclose(a[0, :, 2], a[1, :, 2])

    def test_cap(self):
        z = p.policy(np.full((9, 5, 8), 0.5))
        self.assertTrue(z["threshold"][:, :, 6:].all())
        self.assertFalse(z["threshold"][:, :, :6].any())
