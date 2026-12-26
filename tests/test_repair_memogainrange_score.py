import unittest

import numpy as np
import rtm_repair_memogainrange_score as s


class Score(unittest.TestCase):
    def test_empty(self):
        z = {
            "grid": np.zeros((2, 4, 1024, 2, 2)),
            "forced": np.ones((2, 4, 1024), bool),
        }
        z["bounds"] = z["grid"] + np.array([-1e-13, 1e-13])
        r = {"signals": np.zeros((4, 1024, 2, 6))}
        ref = {
            "vote": np.zeros((2, 4, 1024, 36)),
            "margins": np.zeros((2, 4, 1024, 36)),
        }
        y = s.evaluate(z, [r, r], ref)
        np.testing.assert_array_equal(y["fixed"], 1)
        np.testing.assert_array_equal(y["oracle"], 0.5)
        z["bounds"][:] = [-1, 1]
        y = s.evaluate(z, [r, r], ref)
        np.testing.assert_array_equal(y["fixed"], 0)
        np.testing.assert_array_equal(y["upper"], 1)

    def test_edges(self):
        a = np.array([1e-12, np.nextafter(1e-12, np.inf)])
        np.testing.assert_array_equal(s.signs(a), [0, 1])
