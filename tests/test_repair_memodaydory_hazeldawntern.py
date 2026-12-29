import unittest

import numpy as np
import rtm_repair_memodaydory_hazeldawntern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(186956001)
        for k in range(8):
            m.trial(186956001 + 100 * k, k, trained, 32)

    def test_condition(self):
        x = np.array([[1] * 12 + [-1] * 4])
        np.testing.assert_allclose(m.posterior(x, 1), [-16 / 18])
        np.testing.assert_allclose(m.posterior(x, 0), [8 / 18])
        self.assertLess(m.posterior(x)[0], 0)
