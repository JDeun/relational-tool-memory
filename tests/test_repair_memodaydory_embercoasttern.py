import unittest

import rtm_repair_memodaydory_embercoasttern as m


class Directions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.a.c.fit(184156001)

    def test_answers(self):
        for k in range(8):
            m.trial(184156101 + k, k, self.model, 48)

    def test_kernel(self):
        for k in range(8):
            for R in m.graph(184156201 + k, k):
                m.np.testing.assert_allclose(R.sum(2), 1)

    def test_reference(self):
        task = m.job(184156301, 0, 32)
        st = m.s.start(task, self.model)
        _, v, _ = m.s.finish(task, self.model, st, st[-1])
        R = m.graph(184156301, 0)[0]
        p = m.project(v, self.model[1][2], R)
        m.np.testing.assert_allclose(
            p, m.project(v, self.model[1][2], R, True), atol=1e-14, rtol=0
        )
