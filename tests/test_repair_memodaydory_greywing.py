import unittest

import rtm_repair_memodaydory_greywing as t


class Profiles(unittest.TestCase):
    def test_fold(self):
        self.assertEqual(t.fold([2, -1], [3, 4, -2]), ((-4, 2), (t.Q(-3, 2), -2)))
        with self.assertRaises(ValueError):
            t.fold([1], [1, 0])

    def test_cutoff(self):
        self.assertEqual(t.counts(6)["double"], [912, 864])
        self.assertEqual(t.counts(6)["single"], [528, 480])
