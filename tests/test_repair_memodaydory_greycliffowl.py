import unittest

import numpy as np
import rtm_repair_memodaydory_greycliffowl as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(190356001)
        for k in range(8):
            m.trial(190356001 + 100 * k, k, trained, 32)

    def test_threshold(self):
        x = np.array([[0.495, 0.505], [0.48, 0.52]])
        p = np.zeros(2, int)
        np.testing.assert_equal(m.margin(x, p, p, 1 - p, 0.02), [0, 1])
