import unittest

import numpy as np
import rtm_repair_memodaydory_chalkdawnrobin as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(192556001)
        for k in range(8):
            m.trial(192556001 + 100 * k, k, trained, 32)

    def test_equal(self):
        self.assertFalse(
            m.safe(np.zeros((2, 4)), np.zeros(2), np.ones(4), np.zeros(4)).any()
        )
