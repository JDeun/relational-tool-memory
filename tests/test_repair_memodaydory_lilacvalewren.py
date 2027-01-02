import unittest

import numpy as np
import rtm_repair_memodaydory_lilacvalewren as t


class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(203366001 + 50)
        cls.policy = t.tune(203366001, cls.trained, "learned")

    def test_arms(self):
        for k in range(8):
            t.trial(203366001 + 100 * k, k, (self.trained, self.policy), 48)

    def test_schedule(self):
        self.assertEqual(len(set(t.schedule())), 144)
        self.assertEqual(t.method("memory"), t.method("direct"))

    def test_masks(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                out = t.exercise(
                    t.route.job(203366104, 1, 40),
                    t.compiled(arm, self.trained, self.policy),
                    arm,
                    reads=reads,
                )
                self.assertEqual(len(out[0]), 8)
                self.assertEqual(out[0][3 + reads : 7], [0] * (4 - reads))

    def test_prefix(self):
        state = t.compiled("memory", self.trained, self.policy)[1][0][-1]
        for k in (1, 4):
            z = 203366001 + 100 * k
            R, F, _, data, gate = t.collect(z, k, state)
            r, _f, M, _, ask, _ = t.u.circuit(z, k)
            prior, _ = t.u.past(z, k)
            obs = t.u.collect(z, r, ask)
            _, _, replies = data[-3:]
            np.testing.assert_array_equal(obs[2][: len(replies)], replies)
            v = t.net.fit(R, M, t.u.subset(obs, 0, len(replies)), prior)[0]
            np.testing.assert_array_equal(gate, t.net.apply(F, v))
