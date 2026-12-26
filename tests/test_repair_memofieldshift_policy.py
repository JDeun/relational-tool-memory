import unittest

import numpy as np
import rtm_repair_memofieldshift_policy as p


class Belief(unittest.TestCase):
    def test_mean(self):
        c = p.scores()
        np.testing.assert_allclose(c[:, 2, 6], c[0, 2, 6])
        np.testing.assert_allclose(c[1, 4, 5], c[5, 0, 5])
        self.assertTrue((c[..., 0] >= np.minimum(c[..., 5], c[..., 6]) - 1e-14).all())
        self.assertTrue((c[..., 0] <= np.maximum(c[..., 5], c[..., 6]) + 1e-14).all())

    def test_accept(self):
        f = np.array([0.0, 0.2, 0.5, 0.9, 1.0])
        a = p.integrate(f)
        np.testing.assert_allclose(a[0, ..., 1], p.audit.integrate(f, 12))
        np.testing.assert_allclose(a[0, ..., [2, 3, 6, 7]], a[1, ..., [2, 3, 6, 7]])
        np.testing.assert_allclose(a[0, ..., 2, :], a[1, ..., 2, :])
        np.testing.assert_allclose(a[..., 3], 1)
        np.testing.assert_allclose(a[0, 0, :, :, 0], 1)
