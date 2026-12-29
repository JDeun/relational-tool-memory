import unittest

import numpy as np
import rtm_repair_memodaydory_heatherhillgull as t


class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(202166001 + 50)
        cls.policy = t.tune(202166001, cls.trained, "learned")

    def test_arms(self):
        for k in range(8):
            t.trial(202166001 + 100 * k, k, (self.trained, self.policy), 48)

    def test_schedule(self):
        self.assertEqual(len(set(t.schedule())), 144)
        self.assertEqual(t.method("memory"), t.method("direct"))

    def test_masks(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                out = t.exercise(
                    t.route.job(202166104, 1, 40),
                    t.compiled(arm, self.trained, self.policy),
                    arm,
                    reads=reads,
                )
                self.assertEqual(len(out[0]), 8)
                self.assertEqual(out[0][3 + reads : 7], [0] * (4 - reads))

    def test_screen(self):
        for k in (0, 1, 2, 3, 4, 5, 6, 7):
            z = 202166001 + 100 * k
            hist = (self.policy[k][2], np.asarray(self.policy[k][3]))
            _R, _F, _, obs, gate = t.collect(z, k, hist)
            r, f, _, ask, _ = t.trust.site(z, k)
            reference = t.selector.p.collect(z, r, ask)
            expected, _, _, _w, _, use = t.trust.inspect(r, f, reference, hist[0])
            self.assertEqual(len(obs[2]), 384 if use else 288)
            np.testing.assert_array_equal(gate, expected)
            np.testing.assert_array_equal(obs[2], reference[2][: len(obs[2])])
            t.exercise(
                t.route.job(z, k, 424),
                t.compiled("memory", self.trained, self.policy),
                "memory",
                True,
                1,
            )
