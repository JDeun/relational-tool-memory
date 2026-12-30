import unittest

import numpy as np
import rtm_repair_memodaydory_heatherpondswift as d


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = 215566001
        cls.t = d.c.fit(cls.s + 50)
        cls.coef = d.tune(cls.s, cls.t, "sparse")

    def test_paths(self):
        for k in (0, 2, 5, 7):
            d.trial(self.s + 100 * k, k, (self.t, self.coef), 48)

    def test_costs(self):
        self.assertEqual(len(set(d.schedule())), 144)
        for arm in d.ARMS:
            for reads in (1, 2, 4):
                row = d.exercise(
                    d.new_job(self.s + 100, 1, 48),
                    d.compiled(arm, self.t, self.coef),
                    arm,
                    reads=reads,
                )
                self.assertEqual(row[0][3 + reads : 7], [0] * (4 - reads))

    def test_same(self):
        m = d.neural.train(self.s)
        for k in range(8):
            z = self.s + 100 * k
            state = d.neural.net.prior(z, k)
            R, F, M, _, ask, _ = d.inferred.device(z, k)
            obs = d.shared.observations(z, R, ask)[0]
            val, _, _, chosen = d.neural.early(m, R, F, M, obs, state)
            for flag in (False, True):
                y, _, _, idx = d.profile(m, R, F, M, obs, state, flag)
                np.testing.assert_array_equal(chosen, idx)
                np.testing.assert_allclose(val, y, atol=2e-12, rtol=0.0)

    def test_disabled(self):
        z = 215566004
        model = d.neural.train(z)
        model[4].fill(0.0)
        state = d.neural.net.prior(z, 0)
        R, F, M, _, ask, _ = d.inferred.device(z, 0)
        obs = d.shared.observations(z, R, ask)[0]
        before = d.FEATURE.copy()
        d.profile(model, R, F, M, obs, state)
        self.assertEqual((d.FEATURE - before)[1:].tolist(), [0, 0, 0, 0, 0, 1])
