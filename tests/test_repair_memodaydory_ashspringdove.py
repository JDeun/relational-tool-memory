import unittest

import numpy as np
import rtm_repair_memodaydory_ashspringdove as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(197756001 + 50)
        for k in range(8):
            m.trial(197756001 + 100 * k, k, trained, 32)

    def test_mask(self):
        x = np.array([[0.1, 0.9], [0.15, 0.85]])
        a, b = m.guard(x, np.array([0, 1]), np.array([0, 0]))
        np.testing.assert_array_equal(a, [0, 1])
        np.testing.assert_array_equal(b, [True, False])

    def test_ignorance(self):
        self.assertIsNone(m.identify(197756030, lambda flags: np.zeros(len(flags))))

    def test_actual(self):
        z = 197756051
        self.assertEqual(m.identify(z, m.sentinel(z, "stable"))[1], False)
