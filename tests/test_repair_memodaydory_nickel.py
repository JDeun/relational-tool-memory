import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_nickel as n


class TestNickel(unittest.TestCase):
    def test_incomplete(self):
        with self.assertRaises(ValueError):
            n.study([{"seed": 3}])

    def test_independent(self):
        with patch.object(n.a.m, "compile_rule") as fn:
            n.plan(None, "learn", 17, (1, 2, 3), True)
            fn.assert_called_once_with(None, "learn", 17, 1, 2, 3, 3, True)

    def test_mixed(self):
        with patch.object(n.a.m, "compile_rule") as fn:
            n.plan(None, "learn", 21, (2, 0, 1), False)
            fn.assert_called_once_with(None, "learn", 21, 2, 0, 1, 3, False)

    def test_coherence(self):
        counts = [2, 1, 1, 1, 1] * 8
        values = [0.5] * 80
        laws = n.a.estimate(values, [counts, counts])
        for a in laws:
            self.assertEqual(a[0][0], a[1][0] + a[2][0])
            self.assertEqual(a[0][1], a[3][1] + a[4][1])
            self.assertEqual(a[0][0], a[0][1])
