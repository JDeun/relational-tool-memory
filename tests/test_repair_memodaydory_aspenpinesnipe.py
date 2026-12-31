import unittest

import numpy as np
import rtm_repair_memodaydory_aspenpinesnipe as x


class Identity(unittest.TestCase):
    def test_preservation(self):
        rng = x.a.stream(269166001, 99, 0)
        m = rng.dirichlet(np.ones(20)).reshape(10, 2)
        for base in range(10):
            for method in ("schedule", "uniform"):
                v = x.project(m, base, 12, method)
                np.testing.assert_allclose(v.sum(0), m.sum(0))
                self.assertAlmostEqual(v.sum(), 1)
                if method == "uniform":
                    np.testing.assert_array_equal(v[base], m[base])
                else:
                    self.assertAlmostEqual(v[base].sum(), 1 - 12 / 46)

    def test_policy(self):
        seed = 269166001
        params = x.h.fit(seed)
        record = x.trial(seed, 3, params, "steady", True)
        self.assertEqual(record["scores"]["direct"], record["scores"]["memory"])
        for arm in ("schedule", "uniform"):
            self.assertEqual(record["scores"][arm + "_reader"][3], 0)
            self.assertIn(arm, record["post"]["scores"])
