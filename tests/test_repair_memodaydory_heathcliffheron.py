import unittest

import numpy as np
import rtm_repair_memodaydory_heathcliffheron as c


class TestCalibrate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        q = c.q.fit(160556001)
        cls.t = (c.fit(160556001), q, c.f.fit_gain(q, 160556001))

    def test_rate(self):
        self.assertAlmostEqual(self.t[0].rate, 0.74, delta=0.025)
        np.testing.assert_allclose(
            self.t[0].table, [[36 / 37, 0.8], [4 / 13, 0.8]], rtol=0, atol=0.055
        )

    def test_scenarios(self):
        for k in c.a.CASES:
            c.trial(160556100 + k, k, self.t, 128)

    def test_known(self):
        t = c.Session(np.random.default_rng(160556310), 64, 7)
        np.testing.assert_array_equal(c.u(t, self.t[0], 0.4), t._type)

    def test_no_effect(self):
        t = c.Session(np.random.default_rng(160556350), 64, 0)
        np.testing.assert_array_equal(c.posterior(0.75, t.past.run("stay")), 0.5)
