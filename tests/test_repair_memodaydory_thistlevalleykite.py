import unittest

import rtm_repair_memodaydory_thistlevalleykite as e


class Safe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = e.a.c.fit(183156001)

    def test_exact(self):
        for k in range(8):
            e.trial(183156101 + k, k, self.model, 64)

    def test_flat(self):
        _ctx, v, r = e.s.event(183156201, 0, 64, self.model)
        v = v._replace(u=e.np.ones_like(v.u))
        R = e.np.ones((20, 48)) / 48
        bank = e.prepare(v, self.model[1][2], R, e.compile_graph(R))
        out, mask = e.read(bank, r, v, R)
        self.assertTrue(mask.all())
        self.assertTrue((out == 0).all())

    def test_tail(self):
        R, _ = e.g.graph(183156301, 2)
        top, tail = e.compile_graph(R)
        e.np.put_along_axis(R, top, 0, axis=1)
        e.np.testing.assert_array_equal(R.max(1), tail)
