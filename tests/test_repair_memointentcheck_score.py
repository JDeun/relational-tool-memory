import unittest

import numpy as np
import rtm_repair_memointentcheck_score as s


class Marginal(unittest.TestCase):
    def test_perfect(self):
        m = {"vote": np.broadcast_to(np.array([1, -1])[:, None], (2, 64, 2, 2, 6))}
        z = {"order": np.zeros((2, 64, 2, 2, 2, 6), np.int8)}
        d = {"vote": np.broadcast_to(s.labels()[None, ..., None], (2, 4, 1024, 2, 8))}
        ref = {"vote": np.broadcast_to(s.target()[None, ..., None], (2, 4, 1024, 37))}
        y = s.evaluate(ref, d, m, z)
        np.testing.assert_array_equal(y["overall"][:, 0], 1)
        np.testing.assert_array_equal(
            y["overall"][0, 1, 0, 0, 0], [0.75, 0.5625, 0.75, 0.625]
        )
        np.testing.assert_array_equal(
            y["overall"][0, 1, 0, 2, 0], [0.875, 0.75, 0.875, 0.75]
        )
        np.testing.assert_array_equal(
            y["overall"][0, 2, 0, 2, 0], [0.75, 0.5, 0.75, 0.5]
        )

    def test_certainly_wrong(self):
        v = np.broadcast_to(np.array([-1, 1])[:, None], (2, 64, 2, 2, 6))
        l, _r, j = s.attenuation(v, np.ones((2, 64, 2, 2, 2, 6)))
        np.testing.assert_array_equal(l[0, 0, 0, 0, 0], [-1, 0, 1, -1, 1])
        np.testing.assert_array_equal(j[0, 0, 0, 0, 0], [1, -1, -1, -1, 1])
