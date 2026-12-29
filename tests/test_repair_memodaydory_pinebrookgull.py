import unittest

import numpy as np
import rtm_repair_memodaydory_pinebrookgull as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(200956001 + 50)
        for k in range(8):
            m.trial(200956001 + 100 * k, k, trained, 32)

    def test_orthogonal(self):
        x = m.design(np.array([[j >> i & 1 for i in range(6)] for j in range(64)]))
        np.testing.assert_array_equal(x.T @ x, 64 * np.eye(22))

    def test_weights(self):
        x = np.eye(2)[None]
        y = x[:, :, ::-1]
        for z, expected in [(1, x), (-1, y), (0, 0.5 * (x + y))]:
            np.testing.assert_array_equal(m.route(x, y, np.full(2, z)), expected)
