import unittest

import rtm_repair_memodaydory_willowbendkite as m


class Dual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(184556001)

    def test_score(self):
        for k in range(8):
            seed = 184556101 + k
            R = m.h.graph(seed, k)[0]
            S = m.h.graph(seed + 1000, k)[0]
            task = m.h.job(seed, k, 20)
            st = m.s.start(task, self.model)
            _, u, p, rows, _ = st
            order = task._episode.inv.argsort(1)
            args = order, self.model[1][2]
            loc, first, _ = m.plan(st, *args, R, S)
            f = m.b.values(u, p, rows, *args, R)
            z = m.b.values(u, p, rows, *args, S)
            active = m.t.active(u, task.size)
            for q, v in [(first, f), (loc, (f + z) / 2)]:
                self.assertLess(
                    (v.max(0) - v[q, m.np.arange(len(u))])[active].max(initial=0.0),
                    2e-12,
                )

    def test_second(self):
        for k in (0, 7):
            m.trial(184556201 + k, k, self.model, 16)
