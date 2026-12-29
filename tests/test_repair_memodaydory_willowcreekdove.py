import unittest

import numpy as np
import rtm_repair_memodaydory_willowcreekdove as v


class TestDecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, _ = v.y.fit(154856001, False, 128)
        cls.bank = v.build(cls.model)

    def test_expand(self):
        for k in v.m.CASES:
            v.trial(154856100 + k, k, self.model, self.bank, n=16)

    def test_enumerate(self):
        _, _, idx, obs, prior, _, _ = v.enter(self.model, 154856201, 7, 8)
        q, _ = v.compact(self.bank, idx, obs, prior)
        for a in q[0]:
            self.assertLess(v.enumerate_last(a), 2.0e-12)

    def test_mismatch(self):
        _, _, idx, obs, prior, _, _ = v.enter(self.model, 154856301, 3, 32)
        obs[:] = 2
        q, mass = v.compact(self.bank, idx, obs, prior)
        np.testing.assert_allclose(q[:, 0], q[:, 1], rtol=0, atol=2e-14)
        self.assertLess(v.verify(q, mass), 2.0e-12)

    def test_path(self):
        q = np.full((32, 2, 18, 2), 0.4 / 18)
        path = np.full(q.shape[:-1], 1 / 18)
        self.assertLess(v.verify(q, path), 1.0e-14)
        q[:, 0, 0, 0] += 0.01
        q[:, 0, 1, 1] += 0.01
        a, f = v.values(q)
        np.testing.assert_allclose(a[:, 0] - f[:, 0].max(-1), 0.01)
