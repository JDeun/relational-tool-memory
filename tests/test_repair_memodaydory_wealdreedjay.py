import unittest

import rtm_repair_memodaydory_wealdreedjay as r


class TestPolicy(unittest.TestCase):
    def test_restore(self):
        on = True
        trail = []
        for v in (4.0, 3.0, 2.0, 1.0, 2.5):
            on = r.gate(on, v, (2.0, 3.0))
            trail.append(on)
        self.assertEqual(trail, [False, False, False, True, True])

    def test_own(self):
        seed = 289166001
        w, _ = r.f.develop(seed + 30000, 1)
        coef = r.m.fit(seed + 50000, 1)[1]
        heads, _ = r.e.learn(seed + 60000, coef, 1)
        cut = r.calibrate(seed + 70000, coef, 1)
        rule, path = r.sample(seed, 0, 3, coef, heads, cut, "memory")
        pivot = r.q.v.c.pivot(seed, 3)
        self.assertEqual(len(rule.used), 5)
        self.assertTrue(0 <= r.restore(path, coef, pivot, cut, rule) <= 5)
        self.assertEqual(len(r.m.validate(path, coef, pivot)), 24)
        self.assertEqual(len(r.b.reader(seed + 40000, w, 1)), 4)
