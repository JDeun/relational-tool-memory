import unittest

import rtm_repair_memodaydory_mistcoastowl as e


class Safe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = e.a.c.fit(183356001)

    def test_exact(self):
        for k in range(8):
            e.trial(183356101 + k, k, self.model, 64)

    def test_flat(self):
        _ctx, v, r = e.s.event(183356201, 0, 64, self.model)
        v = v._replace(u=e.np.ones_like(v.u))
        R = e.np.ones((20, 48)) / 48
        self.assertFalse(e.plan(R)[1])
        bank = e.prepare(v, self.model[1][2], R, e.plan(R))
        out, mask = e.read(bank, r, v, R)
        self.assertTrue(mask.all())
        self.assertTrue((out == 0).all())

    def test_tail(self):
        R, _ = e.g.graph(183356301, 2)
        (top, tail), ok = e.plan(R)
        self.assertTrue(ok)
        e.np.put_along_axis(R, top, 0, axis=1)
        e.np.testing.assert_array_equal(R.max(1), tail)
