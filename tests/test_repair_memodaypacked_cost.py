import unittest

from rtm_repair_memodaypacked_cost import sustained


class TestSustained(unittest.TestCase):
    def test_strict_lead(self):
        self.assertEqual(sustained([1, 1]), 32)
        self.assertEqual(sustained([1, 0, -1, 1, 2]), 128)
        self.assertIsNone(sustained([1, 1, 0]))
        self.assertIsNone(sustained([-1]))

    def test_bad_data(self):
        for a in ([], [float("nan")], [[1, 2]]):
            with self.assertRaises(ValueError):
                sustained(a)
