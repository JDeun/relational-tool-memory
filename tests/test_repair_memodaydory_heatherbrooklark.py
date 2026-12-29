import unittest

import rtm_repair_memodaydory_heatherbrooklark as m


class Public(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(185156001)
        cls.params = m.m.fit(185156001, cls.model, 32)

    def test_trials(self):
        for k in range(8):
            m.trial(185156101 + k, k, self.model, self.params, 32)

    def test_joint(self):
        u = m.np.array([0.1, 0.9, 0.8, 0.8])
        R = m.np.ones((2, 5, 5)) * 0.2
        self.assertEqual(m.certificate(u, R).tolist(), [False, False, True, True])

    def test_all_public(self):
        task = m.d.job(185156201, 0, 16)
        st = m.s.start(task, self.model)
        _, v, r = m.s.finish(task, self.model, st, st[-1])
        v = v._replace(u=m.np.zeros_like(v.u))
        R = m.d.graph(185156201, 0)[0]
        bank = m.prepare(v, self.model[1][2], R, m.certificate(v.u, R))
        m.np.testing.assert_array_equal(m.read(bank, r, v, R)[0], m.g.public(v))
