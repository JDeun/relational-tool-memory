import unittest

import rtm_repair_memodaydory_summitwillowjay as t


class Risk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.a.c.fit(182756001)

    def test_expected(self):
        w, _u, _p, rows, q = t.s.start(t.s.job(182756101, 6, 64), self.trained)
        _m, P, _Q = rows
        x = P[q, t.np.arange(len(q))]
        v = t.c.b.rates(w, self.trained[0], q, t.np.ones(len(q)))
        r = sum(abs(v[j] - v[2]) * (1 + y * x) / 2 for j, y in enumerate([-1, 1]))
        t.np.testing.assert_allclose(r, t.influence(rows, q), atol=2e-12)

    def test_paired(self):
        for k in range(8):
            row = t.trial(182756201 + k, k, self.trained, 64)
            self.assertEqual(row["info"]["random"][3], row["info"]["route"][3])
