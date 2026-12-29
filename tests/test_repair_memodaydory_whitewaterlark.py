import unittest

import numpy as np
import rtm_repair_memodaydory_whitewaterlark as a


class TestBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = a.s.train(157856001, n=256, steps=(8, 8))

    def test_edit(self):
        for k in a.q.CASES:
            data, e = a.trial(157856010 + k, k, self.t, 32)
            self.assertLess(e, 2e-12)
            if k in (4, 6):
                self.assertEqual(data["memory"][:2], [0, 0])

    def test_worker(self):
        for arm in a.ARMS:
            w = a.q.World(157856101, 32, 1)
            row = a.exercise(w, a.prepare(self.t, arm), arm)
            self.assertEqual(len(row[0]), 8)

    def test_table(self):
        p = a.prepare(self.t, "memory")
        np.testing.assert_allclose(p[-1][-1].sum(1), np.ones(32))

    def test_schedule(self):
        runs = list(a.schedule())
        self.assertEqual(len(set(runs)), 48)
