import unittest

import rtm_repair_memodaydory_silverdunelark as v


class Budget(unittest.TestCase):
    def test_bound(self):
        self.assertEqual(v.bound(True), "91/150")
        self.assertEqual(v.bound(False), "91/100")

    def test_ledger(self):
        seed = 250166001
        counts = v.a.train(seed)
        for k in (0, 3, 5, 7):
            row = v.validate(seed, k, counts)
            self.assertEqual(row["diag"]["revision"], 3)
            self.assertEqual(row["scores"]["direct"], row["scores"]["memory"])

    def test_api(self):
        _, _, _, s = next(v.release(250166001, 4, 3))
        with self.assertRaises(KeyError):
            s.second("early", 0)
        s.first("u", True)
        with self.assertRaises(AssertionError):
            s.first("u", False)
        s.second("u", 2)
        with self.assertRaises(AssertionError):
            s.second("u", 1)
        s.grade({"u": (0, 0)})
        with self.assertRaises(AssertionError):
            s.first("v", False)
