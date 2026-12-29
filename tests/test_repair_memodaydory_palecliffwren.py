import unittest

import rtm_repair_memodaydory_palecliffwren as t


class Costs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(179966001)
        cls.params = t.tune(179966001, cls.trained)

    def test_cases(self):
        for k in range(8):
            t.trial(179966101 + k, k, (self.trained, self.params), 48)

    def test_slots(self):
        self.assertEqual(len(set(t.schedule())), 144)

    def test_serving(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                row = t.exercise(
                    t.g.job(179966201, 1, 32),
                    t.compiled(arm, self.trained, self.params),
                    arm,
                    reads=reads,
                )
                self.assertEqual(len(row[0]), 8)
                self.assertEqual(sum(row[0][3 + reads : 7]), 0)
