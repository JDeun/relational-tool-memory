import unittest

import numpy as np
import rtm_repair_memodaydory_birchmoorauk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(186756001)
        for k in range(8):
            m.trial(186756001 + 100 * k, k, trained, 32)

    def test_recent(self):
        np.testing.assert_array_equal(m.recent(np.array([[1] * 12 + [-1] * 4])), [-1])
