import unittest

import numpy as np
import rtm_repair_memodaydory_jasperrobin as j


class TestRewrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, _ = j.x.fit(152961001, False, 128)

    def test_restore(self):
        for k in j.m.CASES:
            v = j.trial(152961100 + k, k, self.model, 32)
            self.assertLess(v[-1], 2e-12)

    def test_cpu(self):
        for arm in j.ARMS:
            v = j.exercise(j.inputs(152961201, 32, 6), self.model, arm)
            self.assertEqual(len(v[0]), 8)

    def test_order(self):
        self.assertEqual(len(set(j.schedule())), 48)

    def test_identity(self):
        t, stream = j.inputs(152961301, 128, 2)
        s = self.model.base
        _, z = j.m.history(stream, s.plan)
        v = j.aggregate(s.plan, z, t, s.prior.ravel())
        w = j.replace(v, s.plan, s.prior.ravel(), t[-2], z[-1], z[-1])
        np.testing.assert_array_equal(w, v)
