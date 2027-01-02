import unittest

import numpy as np
import rtm_repair_memodaydory_pineduskfinch as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(193756001)
        for k in range(8):
            m.trial(193756001 + 100 * k, k, trained, 32)

    def test_neutral(self):
        R, _ = m.observed(193756001, 0)
        np.testing.assert_array_equal(R, m.layer(R, np.zeros(4)))
        np.testing.assert_allclose(m.layer(R, m.fit(193756001, 0)).sum(2), 1.0)
