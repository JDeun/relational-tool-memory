import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_cross_direction as d


class Directions(unittest.TestCase):
    def test_odd_and_threshold(self):
        x = np.array([[0.0, 0.0], [1e-12, 0], [1e-10, 0], [3.0, 4.0]]).reshape(
            1, 1, 4, 2
        )
        v = d.normalize(x, 1e-12, True)
        np.testing.assert_array_equal(v, -d.normalize(-x, 1e-12, True))
        np.testing.assert_array_equal(v[..., :2], x)
        self.assertFalse(v[0, 0, :2, 2:].any())
        self.assertTrue(v[0, 0, 2, 2:].any())
        y = d.normalize(x, 1e-9, False)
        self.assertFalse(y[0, 0, :3].any())
        np.testing.assert_allclose(y[0, 0, 3], [0.6, 0.8])

    def test_fitting_excludes_schedule_and_transfer(self):
        key = np.array([[g, t, i] for g in range(8) for t in range(2) for i in (1, 3)])
        views = [np.zeros((1, 1, len(key), 1)) for _ in d.NAMES]
        views[0][0, 0, :, 0] = np.where(key[:, 1], -1, 1)
        a = d.study(key, views, 0)
        b = d.study(key, views, 1)
        self.assertTrue((np.asarray(a["beta"][0]) > 0).all())
        np.testing.assert_allclose(a["beta"][0], -np.asarray(b["beta"][0]))
        views[0][0, 0, key[:, 0] >= 4, 0] = 300.0
        c = d.study(key, views, 0)
        np.testing.assert_array_equal(a["beta"], c["beta"])
        self.assertLess(a["R5473"]["reply"]["means"][0][0], 0.01)
        self.assertGreater(a["R5473"]["schedule"]["means"][0][0], 0.99)
