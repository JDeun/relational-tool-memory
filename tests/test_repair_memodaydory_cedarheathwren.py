import unittest

import numpy as np
import rtm_repair_memodaydory_cedarheathwren as a


class Exit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = 213956001
        cls.model = a.train(cls.s)

    def test_match(self):
        for k in (0, 1, 3, 7):
            s = self.s + 100 * k
            m = a.net.prior(s, k)
            R, F, M, _, ask, _ = a.agent.device(s, k)
            obs = a.net.observations(s, R, ask)[0]
            X, Z, _, _ = a.net.describe(R, F, M, obs, m, True)
            for mode in ("row", "fixed", "device"):
                z, _, _, j = a.early(self.model, R, F, M, obs, m, mode)
                y, ref = a.full(self.model, X, Z, mode)
                np.testing.assert_array_equal(j, ref)
                np.testing.assert_allclose(y, z, rtol=0, atol=2.0e-12)

    def test_skip(self):
        model = list(self.model)
        model[4] = np.zeros((8, 2))
        self.assertEqual(a.select(model, np.ones((7, 8)), "row").sum(), 0)

    def test_trial(self):
        s = self.s
        row = a.trial(
            s, 0, a.net.core.a.c.fit(s + 50), a.net.core.sensor.learn(s), self.model, 48
        )
        self.assertEqual(row["scores"]["protected"], row["scores"]["fullroute"])
        self.assertEqual(len(row["info"]["unseen"]), 76)
