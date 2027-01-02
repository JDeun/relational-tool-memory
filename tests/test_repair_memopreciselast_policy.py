import unittest

import numpy as np
import rtm_repair_memopreciselast_policy as p


class Tests(unittest.TestCase):
    def test_selector(self):
        from rtm_repair_memopreciselast_verify import _policy

        d = p.io.load(p.src.DEST, p.PINS[7882])
        z = p.policy(d)
        expected = _policy(d)
        self.assertEqual(z.keys(), expected.keys())
        for k in z:
            np.testing.assert_allclose(z[k], expected[k], atol=1e-12, rtol=0)

    def test_change(self):
        d = {
            "trainRuns": np.zeros((64, 3, 3)),
            "trainKey": np.zeros((1024, 3, 57)),
            "testKey": np.zeros((64, 2, 2, 2, 2, 3, 57)),
        }
        z = p.policy(d)
        np.testing.assert_allclose(z["older"][..., 0], 0.5)
        np.testing.assert_allclose(z["older"][..., 3], 0.5)
