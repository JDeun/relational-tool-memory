import unittest

import numpy as np
import rtm_repair_memodaydory_rainwoodlark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(187356001)
        for k in range(8):
            m.trial(187356001 + 100 * k, k, trained, 32)

    def test_compose(self):
        coef = np.array([[0.2, 0.3], [0.4, -0.2]])
        mixed = m.compose(coef, np.array([True, False]), 0.05, 0.90)
        for sign in (-1, 1):
            np.testing.assert_allclose(
                mixed[0, :, 0] + sign * mixed[1, :, 0],
                (coef[0] + sign * coef[1]) * (0.05 + sign * 0.90),
            )
        np.testing.assert_equal(mixed[:, :, 1], coef)
