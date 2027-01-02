import unittest

import rtm_repair_memodaydory_moorlandauk as r


class Reachable(unittest.TestCase):
    def test_cut(self):
        self.assertTrue(r.collision({"d": 1e-12, "u": 0, "state": 0.1}))
        self.assertFalse(r.collision({"d": 1e-13, "u": 0, "state": 1e-6}))
        self.assertFalse(r.collision({"d": 0, "u": 2e-12, "state": 0.1}))

    def test_pair(self):
        seed = 288166001
        coef = r.m.fit(seed + 50000, 1)[1]
        data = r.bundle(seed, 2, "return", True, coef)
        self.assertEqual(data["scores"]["memory"], data["scores"]["direct"])
        self.assertEqual(data["scores"]["other"][3], 12)
        self.assertEqual(len(data["steps"]), 24)
