import unittest

import numpy as np
import rtm_repair_memoprecise_policy as p


class Lock(unittest.TestCase):
    def test_transfer(self):
        d = p.io.load(p.src.DEST, p.PINS[7882])
        import rtm_repair_memoprecise_verify as independent

        for a, b in zip(p.controls(d), independent._controls(d), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)

    def test_failed(self):
        with self.assertRaises(ValueError):
            p.policy({}, [])

    def test_weights(self):
        data = {
            "testKey": np.zeros(1),
            "trainKey": np.ones((1024, 3, 57)),
            "trainMass": np.ones((1024, 2)),
        }
        with self.assertRaises(ValueError):
            p.controls(data)
