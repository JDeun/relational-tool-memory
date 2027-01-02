import unittest

import numpy as np
import rtm_repair_memodaydory_paleridgewren as w


class TestLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, _ = w.y.fit(155056001, True, 128)
        cls.bank = w.v.build(cls.model)

    def test_scores(self):
        for k in w.m.CASES:
            a = w.trial(155056100 + k, k, self.model, self.bank, 32)
            self.assertEqual(a["scores"]["direct"]["change"], [[0, 0]] * 3)
            self.assertEqual(a["requests"]["endvar"][0], 0)

    def test_actions(self):
        t, _, idx, obs, prior, _, _ = w.v.enter(self.model, 155056201, 1, 513)
        front, pre, last, a, f = w.plans(self.bank, idx, obs, prior, t.coins)
        for i in range(len(idx)):
            self.assertLessEqual(f[i, pre[i], last[i]], a[i, front[i]] + 2e-14)

    def test_passive(self):
        t, _, _idx, obs, _prior, _, _ = w.v.enter(self.model, 155056301, 2, 16)
        pick = np.zeros(16, int)
        self.assertTrue(np.array_equal(w.act(t, 4, pick, "passive").digit, obs))
