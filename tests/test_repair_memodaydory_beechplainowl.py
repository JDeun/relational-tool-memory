import unittest

import rtm_repair_memodaydory_beechplainowl as m


class Value(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(184356001)

    def test_answers(self):
        for k in range(8):
            m.trial(184356101 + k, k, self.model, 12)

    def test_direct(self):
        for k in [0, 7]:
            seed = 184356201 + k
            task = m.h.job(seed, k, 8)
            _, u, p, r, _ = m.s.start(task, self.model)
            op = self.model[1][2]
            R = m.h.graph(seed, k)[0]
            args = u, p, r, task._episode.inv.argsort(1), op
            v = m.values(*args, R)
            m.np.testing.assert_allclose(v, m.brute(*args, R), rtol=0, atol=2e-12)
            self.assertTrue(((v >= 0) & (v <= 1 + 1e-12)).all())
            I = m.np.stack([m.np.eye(task.size)] * 2)
            m.np.testing.assert_allclose(
                m.values(*args, I), m.s.d.score(r, u, p, op.kernel), rtol=0, atol=2e-12
            )
