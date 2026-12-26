import unittest

import numpy as np
import rtm_repair_forwardthird_score as s


class Third(unittest.TestCase):
    def test_identity(self):
        d = {"same": np.tile(np.eye(2, dtype=bool), (16, 1, 1)), **s.p.policy()}
        r = s.select(d)
        self.assertEqual(r[1, 0], r[1, 1])
        d["same"][0] = False
        with self.assertRaises(ValueError):
            s.select(d)

    def test_boundary(self):
        g = np.full((2, 2, 2, 8, 6), 0.5)
        g[..., 3] = 0.53
        x = s.gates(g, np.array([[0.45, 0.55], [0.45, 0.549]]), np.array([True, False]))
        np.testing.assert_array_equal(x["priority"], [[True, False], [False, False]])
        self.assertTrue(x["internal"][0].all())
