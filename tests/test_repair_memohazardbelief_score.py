import unittest

import numpy as np
import rtm_repair_memohazardbelief_score as s


class Scores(unittest.TestCase):
    def test_integration(self):
        data = np.full((2, 5, 2, 16, 3, 5), 0.5)
        for j in range(5):
            data[0, j, ..., 2] += 0.05 * j
            data[1, j, ..., 2] -= 0.05 * j
        z = {"low": s.p.LOW, "hazard": s.p.HAZARD, "mix": np.zeros((4, 5, 3, 96, 3))}
        z["mix"][:, :, :, :, 1] = 1
        z["mix"][:, :, 0] = [1, 0, 0]
        z["mix"][:, :, 2] = [0, 0, 1]
        y = s.evaluate({"riskgroups": data}, z)
        g = y["groups"]
        np.testing.assert_allclose(g[..., 0], g[..., 5])
        np.testing.assert_allclose(g[..., 2], 1 - g[..., 5])
        np.testing.assert_allclose(g[..., 4], 0.5)
        np.testing.assert_allclose(y["gain"], 0.1)
        np.testing.assert_allclose(y["gap"], 0)
        self.assertTrue(y["keep"].all())
        self.assertFalse(y["superior"].any())
        data[1, 0, 0, 0, 0, 1] = 0.9
        with self.assertRaises(AssertionError):
            s.evaluate({"riskgroups": data}, z)
