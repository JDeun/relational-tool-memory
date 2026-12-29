import unittest

import numpy as np
import rtm_repair_memodaydory_whitegrovelark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(188756001)
        for k in range(8):
            m.trial(188756001 + 100 * k, k, trained, 32)

    def test_moments(self):
        y = np.array([1, 1, 1, -1, -1])
        np.testing.assert_allclose(
            m.recover(0.15 + 0.75 * y, 0.45 + 0.45 * y, (0.45, 0.45)),
            [0.15, 0.75, 0.30],
        )
