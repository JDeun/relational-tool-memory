import unittest

import rtm_repair_memodaydory_eastwoldjay as t


class Gain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = t.a.c.fit(180156001)

    def test_controls(self):
        table = t.m.compile_table(self.trained[1][2])
        for k in range(8):
            t.trial(180156101 + k, k, self.trained, table, 64)

    def test_prior(self):
        def compare(w, u, log, model, coef):
            total, prior = t.score(w, u, log, model, coef)
            t.np.testing.assert_allclose(prior[0], prior[2], rtol=0, atol=2e-12)
            t.np.testing.assert_allclose(
                total,
                t.a.j.values(w, u, log, model, coef, "memory"),
                rtol=0,
                atol=2e-12,
            )
            return t.m.b.pick(total)

        t.a.event(180156201, 3, 64, self.trained, compare)
