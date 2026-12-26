import unittest

import numpy as np
import rtm_repair_memopickprobe_score as s


class Choice(unittest.TestCase):
    def test_versions(self):
        v = np.zeros((2, 64, 2, 2, 2, 11), np.int8)
        v[:, :, 0] = np.array([1, -1])[:, None]
        w = np.full((64, 2, 6), 0.5)
        w[..., 0] = 1
        y = s.condition(v, w, 0.5, 0.9)
        np.testing.assert_allclose(y[..., 0], 0.9)
        np.testing.assert_allclose(y[..., 1], 0.7)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, {}, {"priority": np.array([])})
