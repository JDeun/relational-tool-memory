import unittest

import numpy as np
import rtm_repair_memofield_data as p


class Fields(unittest.TestCase):
    def test_manual(self):
        ok = ("f", (), (), (min, max), (3, 5), (2, 6), (3, 5, 2, 6))
        np.testing.assert_array_equal(p.capture([ok])[0, :, 2], ["5", "6"])
        with self.assertRaises(ValueError):
            p.capture([(*ok[:-1], (3, 5, 6, 2))])

    def test_all(self):
        x = p.report()[1]
        self.assertEqual(x["texts"].shape, (64, 2, 4))
        for en, ko in x["texts"]:
            self.assertTrue(all(any("가" <= c <= "힣" for c in s) for s in ko))
            self.assertTrue(all(not any("가" <= c <= "힣" for c in s) for s in en))
        self.assertFalse(np.any(x["runs"][:, :, 1] == x["runs"][:, :, 2]))

    def test_rank_control(self):
        for part in (p.cases()[:32], p.cases()[32:]):
            self.assertEqual(sum((a > b) != (c > d) for *_, (a, b, c, d) in part), 16)
