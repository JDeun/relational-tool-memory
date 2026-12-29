import unittest

import rtm_repair_memodaydory_grayfieldwren as t


class Costs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(185566001)
        cls.params = t.tune(185566001, cls.trained, "learned")

    def test_cases(self):
        for k in range(8):
            t.trial(185566101 + k, k, (self.trained, self.params), 48)

    def test_slots(self):
        self.assertEqual(len(set(t.schedule())), 144)

    def test_serving(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                row = t.exercise(
                    t.route.job(185566201, 1, 32),
                    t.compiled(arm, self.trained, self.params),
                    arm,
                    reads=reads,
                )
                self.assertEqual(len(row[0]), 8)
                self.assertEqual(sum(row[0][3 + reads : 7]), 0)
