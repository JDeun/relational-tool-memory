import unittest

import numpy as np
import rtm_repair_memoorbit_score as s


class TestDisplays(unittest.TestCase):
    def test_consistency(self):
        v = np.zeros((5, 2, 64, 8, 4, 18), np.int8)
        v[..., 0] = s.signs().reshape(64, 8, 4)
        v[0, :, :, ::4, :, 0] = 0
        z = s.evaluate({"vote": v})
        np.testing.assert_allclose(z["expected"][0, :, 0], 0.875)
        np.testing.assert_allclose(z["inconsistent"][0, :, 0], 1.0)
        np.testing.assert_allclose(z["inconsistent"][1:, :, 0], 0.0)
        self.assertTrue(z["direct"])
        np.testing.assert_allclose(z["p"], 2 / 65536)

    def test_fail(self):
        v = np.zeros((5, 2, 64, 8, 4, 18), np.int8)
        v[-1, :, :, 1, :, 0] = 1
        with self.assertRaises(ValueError):
            s.evaluate({"vote": v})

    def test_noop(self):
        result = s.evaluate({"vote": np.zeros((5, 2, 64, 8, 4, 18), np.int8)})
        self.assertFalse(result["retain"].any())
        np.testing.assert_allclose(result["adjusted"], 1.0)
