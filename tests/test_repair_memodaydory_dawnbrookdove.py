import unittest

import rtm_repair_memodaydory_dawnbrookdove as d


class Matched(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = 218566001
        cls.t = d.c.fit(cls.s + 50)
        cls.coef = d.tune(cls.s, cls.t, "four")

    def test_schedule(self):
        self.assertEqual(len(set(d.schedule())), 48)
        self.assertEqual({t[-1] for t in d.schedule()}, {1, 4})

    def test_replay(self):
        for k in (0, 7):
            v = d.REUSE.copy()
            d.trial(self.s + 100 * k, k, (self.t, self.coef), 64)
            n, m, r, u, _check, _ret = d.REUSE - v
            self.assertEqual((n, m, r + u), (4, 12, 12))

    def test_read_cost(self):
        case = d.trace_review(self.s, 0)
        self.assertEqual(set(case), set(d.MODES))
        self.assertEqual([case[k][4] for k in d.MODES], [64, 64, 64, 256])
        for line in case.values():
            self.assertEqual(sum(line[:3]), line[3])
