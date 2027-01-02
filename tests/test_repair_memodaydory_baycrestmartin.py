import unittest

import rtm_repair_memodaydory_baycrestmartin as e


class Safe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = e.a.c.fit(183556001)

    def test_exact(self):
        for k in range(8):
            e.trial(183556101 + k, k, self.model, 64)

    def test_flat(self):
        _ctx, v, r = e.s.event(183556201, 0, 64, self.model)
        v = v._replace(u=e.np.ones_like(v.u))
        R = e.np.ones((20, 48)) / 48
        bank = e.prepare(v, self.model[1][2], R)
        out, mask = e.read(bank, r, v, R)
        self.assertTrue(mask.all())
        self.assertTrue((out == 0).all())
