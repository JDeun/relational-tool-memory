import unittest

import rtm_repair_memodaydory_glenorchardwren as m


class Bounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = m.a.c.fit(184756001)

    def test_rows(self):
        for k in range(8):
            m.trial(184756101 + k, k, self.trained, 48)

    def test_flat(self):
        seed = 184756201
        task = m.job(seed, 0, 16)
        st = m.s.start(task, self.trained)
        _ctx, v, r = m.s.finish(task, self.trained, st, st[-1])
        v = v._replace(u=m.np.ones_like(v.u))
        R = m.np.ones((2, 18, 56)) / 56
        bank = m.prepare(v, self.trained[1][2], R)
        out, mask = m.read(bank, r, v, R)
        self.assertTrue(mask.all())
        self.assertTrue((out == 0).all())

    def test_bound(self):
        R = m.graph(184756301, 4)[0]
        top, d, ok = m.shortlist(R)
        m.np.put_along_axis(R, top, 0.0, axis=2)
        self.assertTrue(ok)
        m.np.testing.assert_array_equal(d, R.max(2))
