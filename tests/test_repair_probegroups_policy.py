import unittest

import numpy as np
import rtm_repair_probegroups_policy as src


class Groups(unittest.TestCase):
    def test_one(self):
        x, m = src.histories(1)
        self.assertEqual(x.shape, (65, 65))
        np.testing.assert_array_equal(src.infer(m), 0.5)

    def test_one_context(self):
        for g in src.SIZES:
            p = src.distribution(g)
            np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-14)
            np.testing.assert_allclose(p @ np.arange(g + 1) / g, 2 / 7)
        with self.assertRaises(ValueError):
            src.distribution(3)

    def test_unseen_distribution_not_used(self):
        _, mass = src.histories(32)
        prior = src.infer(mass)
        mass[:, 3] = np.nan
        np.testing.assert_array_equal(prior, src.infer(mass))
