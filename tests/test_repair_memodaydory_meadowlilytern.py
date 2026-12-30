import unittest

import numpy as np
import rtm_repair_memodaydory_meadowlilytern as d


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = 216566001
        cls.t = d.c.fit(cls.s + 50)
        cls.coef = d.tune(cls.s, cls.t, "sparse")

    def test_schedule(self):
        self.assertEqual(len(set(d.schedule())), 48)
        self.assertEqual({t[-1] for t in d.schedule()}, {1, 4})

    def test_replay(self):
        for k in (0, 7):
            v = d.REUSE.copy()
            d.trial(self.s + 100 * k, k, (self.t, self.coef), 64)
            n, m, r, u, _check, _ret = d.REUSE - v
            self.assertEqual((n, m, r + u), (4, 12, 12))

    def test_profile(self):
        params = d.compiled("memory", self.t, self.coef)[1][0][3]
        for k in range(8):
            s = self.s + 100 * k
            state = d.neural.net.prior(s, k)
            R, F, M, _, ask, _ = d.inferred.device(s, k)
            obs = d.shared.observations(s, R, ask)[0]
            val, _, _, j = d.neural.early(params, R, F, M, obs, state)
            for eager in (False, True):
                y, _, _, chosen = d.profile(params, R, F, M, obs, state, eager)
                np.testing.assert_array_equal(j, chosen)
                np.testing.assert_allclose(val, y, atol=2e-12, rtol=0)
