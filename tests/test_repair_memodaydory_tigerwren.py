import unittest

import numpy as np
import rtm_repair_memodaydory_tigerwren as t


class Audit(unittest.TestCase):
    def test_prospective(self):
        a = "learned"
        rows = t.generate(np.random.default_rng(813721), t.LAWS[3], 2, 5)
        s = t.observe(t.start((2, 12), a), a, rows[0, 0])
        p = t.decisions(t.pred(s, a))[0]
        var = 0.0
        for k in (False, True):
            z = t.condition(s, np.full(p.shape, k), t.A)
            mass = (s * (t.A if k else 1 - t.A)).sum((-1, -2))
            var += mass * (t.decisions(t.pred(z, a))[0] - p) ** 2
        self.assertTrue(np.allclose(var, t.values(s, a)))
        mask, trace = t.run(rows, a)
        self.assertTrue((mask.sum(2) == 3).all())
        rows[:-1, 1] ^= ~mask
        repeat, out = t.run(rows, a)
        self.assertTrue(np.array_equal(mask, repeat))
        self.assertTrue(np.array_equal(trace[1], out[1]))

    def test_grade(self):
        x = t.trial(t.generate(np.random.default_rng(813723), t.LAWS[3], 1, 5))
        self.assertEqual(x["fixed"][0], x["fixed"][1])
        self.assertEqual(x["random"][1][:5], x["learned"][1][:5])
