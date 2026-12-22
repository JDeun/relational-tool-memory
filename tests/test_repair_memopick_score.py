import unittest

import numpy as np
import rtm_repair_memopick_score as s


class Gates(unittest.TestCase):
    def test_paths(self):
        v = np.zeros((2, 64, 2, 2, 2, 11), np.int8)
        v[..., 0] = np.array([1, -1])
        v[..., 4] = np.array([1, -1])[:, None]
        c = {"control": np.zeros((48, 4))}
        y = s.evaluate({"vote": v}, [c, c])
        np.testing.assert_allclose(y["summary"][:, 0], 0.95)
        np.testing.assert_allclose(y["summary"][:, 4], 0.875)
        np.testing.assert_array_equal(y["keep"], True)
        c["control"][:3, 2] = 1
        np.testing.assert_array_equal(
            s.evaluate({"vote": v}, [c, c])["preserved"], False
        )

    def test_zero(self):
        v = np.zeros((2, 64, 2, 2, 2, 11), np.int8)
        y = s.conditional(v, 0.25, 0.9)
        np.testing.assert_allclose(y, 0.5)
        v[0, 0, 0, 0, 0, 0] = 2
        with self.assertRaises(ValueError):
            s.conditional(v, 0.25, 0.9)
