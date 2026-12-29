import unittest

import numpy as np
import rtm_repair_memodaydory_greyshorehawk as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(201956001 + 50)
        for k in range(8):
            m.trial(201956001 + 100 * k, k, trained, 32)

    def test_reconstruct(self):
        seed = 201956015
        R, F, _law, ask, _score = m.site(seed, 4)
        obs = m.p.collect(seed, R, ask)
        v = m.hypotheses(R, obs, 0)
        np.testing.assert_allclose(
            m.project(v, F, np.eye(6)[4]), m.bank.fit(R, F, obs), atol=1e-12, rtol=0
        )
        z, full, prefix, w, _first, use = m.inspect(R, F, obs, 0)
        np.testing.assert_array_equal(z, full if use else prefix)
        self.assertAlmostEqual(w.sum(), 1.0)

    def test_flat(self):
        R, _F, _, ask, _ = m.site(201956003, 1)
        obs = m.p.collect(201956003, R, ask)
        H = m.hypotheses(R, obs, 1)
        X, row, y = obs
        np.testing.assert_allclose(m.weigh(R, H, (X, row, y * 0)), np.ones(6) / 6)
