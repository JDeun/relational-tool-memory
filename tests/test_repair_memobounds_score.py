import unittest

import numpy as np
import rtm_repair_memobounds_score as s


class Bounds(unittest.TestCase):
    def test_cross(self):
        x = np.array([[0.1, 0.8, 0.05, 0.0, -0.1], [-0.3, 0.1, 0.2, -0.5, 0.2]])
        np.testing.assert_allclose(s.limits(x), [0.25, 1.0, 1.0, 0.0, -1])

    def test_copy(self):
        z = {
            "mix": np.array([[0, 0], [0.2, 0], [0, 0.5], [0.2, 0.5], [0.1, 0]]),
            "endpoint": np.full((3, 9, 8, 2, 2, 4), 0.5),
            "passed": np.ones(2, bool),
        }
        z["endpoint"][..., 0] = np.array([0.6, 0.3, 0.4])[:, None, None, None, None]
        y = s.evaluate(z)
        np.testing.assert_allclose(y["bound"], 1 / 3)
        np.testing.assert_allclose(y["rate"][-1, ..., 0], 0.57)
        np.testing.assert_allclose(y["mean"], -0.03)
        self.assertFalse(y["valid"].any())
