import unittest

import rtm_repair_memodaydory_cedarlakepipit as t


class TestBench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.c.fit(198166001 + 50)
        cls.params = t.tune(198166001, cls.trained, "learned")

    def test_branches(self):
        for k in range(8):
            t.trial(198166001 + 100 * k, k, (self.trained, self.params), 48)

    def test_grid(self):
        self.assertEqual(len(set(t.schedule())), 144)

    def test_reads(self):
        for arm in t.ARMS:
            for reads in (1, 2, 4):
                self.assertEqual(
                    len(
                        t.exercise(
                            t.route.job(198166102, 1, 32),
                            t.compiled(arm, self.trained, self.params),
                            arm,
                            reads=reads,
                        )[0]
                    ),
                    8,
                )
