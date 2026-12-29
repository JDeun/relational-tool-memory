import unittest

import numpy as np
import rtm_repair_memodaydory_silvergatejay as t


class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(203766001 + 50)
        cls.policy = t.tune(203766001, cls.trained, "learned")

    def test_arms(self):
        for k in range(8):
            t.trial(203766001 + 100 * k, k, (self.trained, self.policy), 48)

    def test_schedule(self):
        self.assertEqual(len(set(t.schedule())), 144)
        self.assertEqual(t.method("memory"), t.method("direct"))

    def test_masks(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                out = t.exercise(
                    t.route.job(203766104, 1, 40),
                    t.compiled(arm, self.trained, self.policy),
                    arm,
                    reads=reads,
                )
                self.assertEqual(len(out[0]), 8)
                self.assertEqual(out[0][3 + reads : 7], [0] * (4 - reads))

    def test_update(self):
        x = np.eye(6)
        y = x.copy()
        y[0, 3] = 0.01
        np.testing.assert_array_equal(
            t.affected(x, y), [False, False, True, True, False, False]
        )

    def test_large(self):
        for k in (0, 7):
            t.exercise(
                t.route.job(203766001 + 100 * k, k, 480),
                t.compiled("memory", self.trained, self.policy),
                "memory",
                True,
                4,
            )
