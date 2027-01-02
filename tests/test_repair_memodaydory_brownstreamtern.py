import unittest

import numpy as np
import rtm_repair_memodaydory_brownstreamtern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(189556001)
        for k in range(8):
            m.trial(189556001 + 100 * k, k, trained, 32)

    def test_projection(self):
        coef = np.array([[0.45, 0.45, 0.35], [0.45, -0.45, 0.55]])
        ok = m.base.channel(coef, 0.42)
        np.testing.assert_allclose(m.restrict(ok, coef), ok)
        joint = m.base.channel(coef, 0.42, 0.90)
        self.assertGreater(abs(m.restrict(joint, coef) - joint).max(), 0.1)
