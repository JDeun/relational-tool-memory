import unittest

import numpy as np
import rtm_repair_memodaydory_hazelgrovesnipe as z


class Roles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = z.train(156056001, True, 128)

    def test_all(self):
        for k in z.m.CASES:
            row = z.trial(156056100 + k, k, self.model, 32)
            self.assertLess(row["error"], 2e-12)
            self.assertEqual(row["requests"]["direct"], 0)

    def test_unused(self):
        (tags, stream), _, _ = z.scenarios(156056201, 32, 7)
        _, idx = z.history(stream, self.model.base.plan, 32)
        values = z.evidence(self.model.lookup, idx)
        before = z.infer(self.model, values, tags)[0]
        values[-1, 7] = np.nan
        after = z.infer(self.model, values, tags)[0]
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])

    def test_new(self):
        (tags, stream), _, _ = z.scenarios(156056301, 32, 9)
        _, idx = z.history(stream, self.model.base.plan, 32)
        values = z.evidence(self.model.lookup, idx)
        answer = z.infer(self.model, values, tags, True)[0]
        np.testing.assert_array_equal(answer["memory"], answer["current"])

    def test_diagonal(self):
        r = self.model.base.prior.ravel()
        q, _ = z.session(np.ones((8, 10, 9)), np.zeros((8, 10), bool), r, 0.13)
        np.testing.assert_allclose(q, np.broadcast_to(r, q.shape))
