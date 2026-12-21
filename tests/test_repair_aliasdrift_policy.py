import unittest

import numpy as np
import rtm_repair_aliasdrift_policy as p


class Forecast(unittest.TestCase):
    def test_between_checks(self):
        to = p.transitions()
        self.assertEqual(to[0, 0], 6)
        self.assertEqual(to[400, 0], 394)
        self.assertEqual(to[200, 0], 200)
        self.assertTrue((to[:, 1] <= to[:, 0]).all())
        self.assertTrue((to[:, 2] >= to[:, 0]).all())
        self.assertTrue((np.diff(to, axis=0) >= 0).all())
        self.assertEqual(to[24, 0], 30)

    def test_terminal(self):
        to = p.transitions()
        value, buy = p.plan(to)
        self.assertFalse(value[-1].any())
        np.testing.assert_array_equal(buy[-1], np.arange(401) / 400 > 119 / 580)
        self.assertLessEqual(value[0, 200], 64 * 0.08)
        with self.assertRaises(ValueError):
            p.plan(to.astype(float))
        with self.assertRaises(ValueError):
            p.plan(to + 500)
