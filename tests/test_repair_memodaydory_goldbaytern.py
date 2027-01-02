import unittest

import numpy as np
import rtm_repair_memodaydory_goldbaytern as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(202356001 + 50)
        for k in range(8):
            m.trial(202356001 + 100 * k, k, trained, 32)

    def test_independent_scores(self):
        for k in (1, 4):
            R, F, _, ask, _ = m.f.site(202356003, k)
            obs = m.p.collect(202356003, R, ask)
            z, prev, rank, _odd, _w, u, v = m.refit(R, F, obs, 2)
            np.testing.assert_allclose(
                rank, m.f.bank.fit(R, F, obs), atol=2.0e-12, rtol=0
            )
            np.testing.assert_allclose(
                prev, m.f.inspect(R, F, obs, 2)[1], atol=2.0e-12, rtol=0
            )
            swapped = m.refit(R, F, tuple(np.roll(x, 192, axis=0) for x in obs), 2)
            np.testing.assert_allclose(swapped[0], z, atol=2.0e-12, rtol=0)
            np.testing.assert_array_equal(swapped[-1], u)
            np.testing.assert_array_equal(swapped[-2], v)

    def test_mass(self):
        R, F, _, ask, _ = m.f.site(202356013, 7)
        z, *_ = m.refit(R, F, m.p.collect(202356013, R, ask), 0)
        self.assertLessEqual(np.abs(z).max(), 1.0)
