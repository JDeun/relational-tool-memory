import unittest

import rtm_repair_memodaydory_duskbeachauk as t


class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(200566001 + 50)
        cls.policy = t.tune(200566001, cls.trained, "learned")

    def test_arms(self):
        for k in range(8):
            t.trial(200566001 + 100 * k, k, (self.trained, self.policy), 48)

    def test_schedule(self):
        self.assertEqual(len(set(t.schedule())), 144)
        self.assertEqual(t.method("memory"), t.method("direct"))

    def test_masks(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                out = t.exercise(
                    t.route.job(200566104, 1, 40),
                    t.compiled(arm, self.trained, self.policy),
                    arm,
                    reads=reads,
                )
                self.assertEqual(len(out[0]), 8)
                self.assertEqual(out[0][3 + reads : 7], [0] * (4 - reads))
