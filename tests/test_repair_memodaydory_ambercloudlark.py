import unittest

import numpy as np
import rtm_repair_memodaydory_ambercloudlark as a


class TestEdit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = a.z.train(156656001, False, 128)

    def test_edits(self):
        for k in a.m.CASES:
            x = a.trial(156656100 + k, k, self.model, 16)
            self.assertLess(x[-1], 2e-12)
            if k == 9:
                self.assertEqual(x[1:4], [0] * 3)

    def test_worker(self):
        for arm in a.ARMS:
            rows = a.exercise(a.inputs(156656201, 32, 4), self.model, arm)
            self.assertEqual(len(rows[0]), 8)

    def test_runs(self):
        self.assertEqual(len(set(a.schedule())), 48)

    def test_raw(self):
        _tags, stream, _ = a.inputs(156656301, 32, 4)
        buf, idx = a.z.history(stream, self.model.base.plan, 32)
        for j, (v, q) in enumerate(zip(buf, idx)):
            if j == 6:
                self.assertFalse(v[-1].any() or q[-1].any())
                v, q = v[:7], q[:7]
            np.testing.assert_array_equal(a.unpack(v), q)
