import unittest

import numpy as np
import rtm_repair_aliasgrid_policy as p


class RoundedPlanning(unittest.TestCase):
    def test_nearest(self):
        to, pos = p.prior.projection()
        np.testing.assert_array_equal(to, p.prior.transitions())
        self.assertLessEqual(np.max(abs(to - pos)), 0.5)
        value, buy = p.prior.plan(to)
        trial = p.rules(400)
        np.testing.assert_array_equal(value, trial["value"][0])
        np.testing.assert_array_equal(buy, trial["buy"][0])

    def test_terminal(self):
        for n in [8, 50]:
            trial = p.rules(n)
            np.testing.assert_array_equal(*trial["buy"][:, -1])
            np.testing.assert_array_equal(*trial["value"][:, -2])
            self.assertEqual(trial["next"].shape, (n + 1, 3))
            np.testing.assert_allclose(trial["value"][:, -1], 0)

    def test_invalid(self):
        for bad in [-4, 3.5, 10**9]:
            with self.assertRaises(ValueError):
                p.prior.projection(bad)
        to, pos = p.prior.projection()
        for bad in (pos + 500, pos * np.nan, pos[:, 0]):
            with self.assertRaises(ValueError):
                p.prior.plan(to, interpolation=bad)
