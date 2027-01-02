import unittest

import numpy as np
import rtm_repair_memodaydory_pinecrownchat as q


class TestSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = q.fit(157456001, 1024)

    def test_response(self):
        t = q.World(157456003, 32, 1)
        record = t.record("passive")
        _same, changed, follow = q.flags(record)
        self.assertTrue(follow.all())
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(q.margin(self.m, record, t.x), np.zeros(64))

    def test_switch(self):
        self.assertGreater(self.m.switch, 0.6)
        self.assertLess(self.m.low, self.m.high)
        t = q.World(157456004, 32, 1)
        log = t.record()
        p = q.post(q.replay(self.m, log), 0.5)
        self.assertFalse(q.trust(t.x, p).any())
        np.testing.assert_array_equal(log.reply, q.edit(q.edit(log)).reply)

    def test_consistency(self):
        for k in q.CASES:
            s = q.trial(157456100 + k, k, self.m, 128)
            self.assertLess(s["error"], 2e-12)
            self.assertEqual(s["scores"]["direct"], s["scores"]["memory"])
            if k in (4, 6):
                self.assertEqual(s["scores"]["passive"], s["scores"]["memory"])

    def test_reverse(self):
        for eps in [0.2, 0.5, 0.8]:
            p = q.post(np.array([[1, 0.1, 1, 0.1]]), eps)
            self.assertAlmostEqual(float(p.sum()), 1.0)
