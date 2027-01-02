import unittest

import numpy as np
import rtm_repair_memopick_policy as p


class Lock(unittest.TestCase):
    def test_transfer(self):
        d = p.io.load(p.src.DEST, p.PINS[7840])
        import rtm_repair_memopick_verify as independent

        coef, choices = p.controls(d)
        np.testing.assert_allclose(coef, independent._ridge(d), atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            choices, independent._controls(d), atol=1e-12, rtol=0
        )

    def test_failed(self):
        with self.assertRaises(ValueError):
            p.policy({}, [])

    def test_weights(self):
        data = {"trainKey": np.ones((1024, 3, 19)), "trainMass": np.ones((1024, 2))}
        with self.assertRaises(ValueError):
            p.controls(data)
