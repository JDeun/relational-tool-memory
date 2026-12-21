import unittest

import numpy as np
from rtm_repair_softread_breakdown import decompose


class Break(unittest.TestCase):
    def test_contributions(self):
        u = np.array([False, False, True, True])
        x = decompose(
            u,
            np.tile([False, True], 2),
            np.array([0.4, 0.3, 0.2, 0.1]),
            np.array([-0.5, 0.5, 1, -1]),
        )
        np.testing.assert_allclose(
            x, [[0.4, 0, 0.2], [0.3, 0.15, 0], [0.2, 0.2, 0], [0.1, 0, 0.1]]
        )
        with self.assertRaises(ValueError):
            decompose(u, u, np.ones(4), np.ones(4))
