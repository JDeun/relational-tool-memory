import unittest

import numpy as np
import rtm_repair_memodaydory_clearpinepipit as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(194956001)
        for k in range(8):
            m.trial(194956001 + 100 * k, k, trained, 32)

    def test_equal(self):
        ids = np.tile([0, 1], (2, 1))
        x = m.certify(
            ids,
            np.ones((2, 2)),
            np.zeros(2),
            np.zeros((2, 5, 2)),
            np.zeros((2, 5)),
            np.zeros(2),
            2,
        )
        self.assertFalse(x[1].any())
