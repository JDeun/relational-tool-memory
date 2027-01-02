import unittest

import numpy as np
import rtm_repair_memodaydory_springcoastlark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(199756001 + 50)
        for k in range(8):
            m.trial(199756001 + 100 * k, k, trained, 32)

    def test_orthogonal(self):
        grid = np.array([[bool(i & (1 << j)) for j in range(6)] for i in range(64)])
        x = m.design(grid)
        np.testing.assert_array_equal(x.T @ x, 64 * np.eye(21))
        np.testing.assert_array_equal(x.sum(0), np.zeros(21))

    def test_same_prefix(self):
        z = 199756034
        R, _, _, port = m.e.b.w.world(z, 1, 4)
        self.assertEqual(m.measure(z, R, port, True), m.measure(z, R, port, False)[0])
