import unittest

import numpy as np
import rtm_repair_memodaydory_willowdawntern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(198556001 + 50)
        for k in range(8):
            m.trial(198556001 + 100 * k, k, trained, 32)

    def test_setting(self):
        for i in range(4):
            R, _F, L, bank = m.world(198556034 + i, 3)
            np.testing.assert_allclose(L.sum(2), 1.0)
            self.assertEqual(m.fixed(198556034 + i, R, bank).shape, (6,))

    def test_no_slope(self):
        self.assertIsNone(m.largest(np.zeros(6)))
