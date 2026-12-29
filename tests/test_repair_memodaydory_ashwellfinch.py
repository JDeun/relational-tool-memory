import unittest

import rtm_repair_memodaydory_ashwellfinch as t


class Workload(unittest.TestCase):
    def test_inventory(self):
        runs = list(t.schedule())
        self.assertEqual(len(runs), 144)
        self.assertEqual(len(set(runs)), 144)
        self.assertEqual({s for s, *_ in runs}, set(range(177741001, 177741004)))

    def test_timings(self):
        model = t.c.fit(177756001)
        for count in (1, 2, 4):
            tests = [
                t.exercise(t.g.job(177756002, 0, 64), model, key, reads=count)
                for key in t.ARMS
            ]
            for x in tests[:5]:
                self.assertEqual(x[1:], tests[0][1:])
                self.assertEqual(x[0][3 + count : 7], [0] * (4 - count))
                self.assertEqual(len(x[0]), 8)

    def test_states(self):
        model = t.c.fit(177756003)
        for k in range(8):
            t.trial(177756101 + k, k, model, 48)
