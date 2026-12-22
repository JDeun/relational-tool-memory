import unittest

import numpy as np
import rtm_repair_memoinfluence_policy as m


class Votes(unittest.TestCase):
    def test_layout(self):
        v = np.zeros((2, 32, 2, 2, 13), np.int8)
        v[..., 0, 9] = 1
        v[..., 1, 5] = -1
        v[..., 0, 10] = -1
        phi = np.zeros((32, 3, 2, 2))
        phi[:] = np.eye(2)
        v[..., 2] = [1, -1]
        r, i = m.dispatch(v, phi)
        self.assertTrue((r[..., 1, 0, 0] == 1).all())
        self.assertTrue((r[..., 1, 1, 0] == -1).all())
        self.assertTrue((r[..., 1, 0, 1] == 0).all())
        self.assertTrue((r[..., 1, 1, 1] == -1).all())
        self.assertTrue((i[..., 0, 0] == -1).all())
        self.assertTrue((i[..., 0, 1] == 1).all())
        self.assertTrue((i[..., 1, 1] == -1).all())

    def test_tie(self):
        np.testing.assert_array_equal(
            m.directions(np.array([-1e-11, 1e-12, 1e-10])), [-1, 0, 1]
        )
