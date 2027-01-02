import unittest

import rtm_repair_memodaydory_greylakemartin as t


class TestBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(195766001)
        cls.params = t.tune(195766001, cls.trained, "learned")

    def test_equal(self):
        for k in range(8):
            t.trial(195766001 + 100 * k, k, (self.trained, self.params), 48)

    def test_schedule(self):
        self.assertEqual(len(set(t.schedule())), 144)

    def test_lengths(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                data = t.exercise(
                    t.route.job(195766102, 1, 32),
                    t.compiled(arm, self.trained, self.params),
                    arm,
                    reads=reads,
                )
                self.assertEqual(len(data[0]), 8)
