import unittest

import numpy as np
import rtm_repair_memodaydory_coppermeadowchat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(201556001 + 50)
        for k in range(8):
            m.trial(201556001 + 100 * k, k, trained, 32)

    def test_equivalent(self):
        for k in (2, 7):
            R, F, _, ask, _ = m.p.site(201556003, k)
            obs = m.p.collect(201556003, R, ask)
            np.testing.assert_allclose(
                m.fit(R, F, obs, 21), m.r.fit(R, F, obs), rtol=0, atol=2.0e-12
            )

    def test_size(self):
        R, _F, _, ask, _ = m.p.site(201556015, 5)
        obs = m.p.collect(201556015, R, ask)
        self.assertEqual(len(set(m.screening(R, obs))), 6)
