import unittest

import numpy as np
import rtm_repair_memodaydory_rainglenchat as r


class Timing(unittest.TestCase):
    def test_evidence(self):
        z = np.array([0.5, 0.5])
        a = np.array([0.8, 0.2])
        b = a[::-1]
        np.testing.assert_allclose(r.combine(r.combine(z, a), b), z)
        np.testing.assert_allclose(r.combine(z, a), a)

    def test_identity(self):
        seed = 290966001
        coef = r.m.fit(seed + 50000, 1)[1]
        result = r.run(seed, 0, "return", True, coef, False)
        self.assertEqual(result["fresh"][0], 0.5)
        self.assertEqual(
            result["checks"][0]["scores"]["one"],
            result["checks"][0]["scores"]["memory"],
        )
        self.assertEqual(
            result["checks"][0]["scores"]["prior"],
            result["checks"][0]["scores"]["frozen"],
        )
