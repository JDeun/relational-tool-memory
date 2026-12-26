"""Constructed single paths and small posterior mixtures for ASTERN."""

import unittest

import rtm_repair_memodaydory_astern as a


class AsternTest(unittest.TestCase):
    def test_change_and_bad_record(self):
        clean = (0, 0, 1, 1)
        inverse = (1, 1, 0, 0)
        for cause in (0, 1):
            self.assertEqual(a.likelihood(clean, inverse, 0, 1, 2, cause), 3**8)
            self.assertEqual(a.likelihood(clean, clean, 0, 1, 2, cause), 3**4)

    def test_known_origin(self):
        rows = a.branches({(0, 2): 1}, 1)
        self.assertEqual(rows["G3"], rows["F"])
        self.assertEqual(rows["F"][0], [[24, 8]])
        self.assertEqual(rows["F"][1], [[21, 7], [3, 1]])
        self.assertEqual(rows["F"][2], [[21, 1], [3, 7]])
        self.assertEqual(a.policy(rows["F"], 32, True), ((2, 3), 28, 32 * 27))

    def test_time_depends_on_target(self):
        rows = a.branches({(0, 1): 1, (1, 3): 1}, 2)
        self.assertEqual(rows["F"][1], [[16, 4], [16, 28]])
        self.assertEqual(rows["F"][3], [[16, 16], [16, 16]])
        self.assertEqual(a.policy(rows["F"], 64, False)[:2], ((1, 2), 44))
        self.assertEqual(a.policy(rows["G3"], 64, False)[:2], ((3,), 56))

    def test_optional_tie_and_stop(self):
        rows = [[[22, 10]], [[14, 1], [8, 9]], [[11, 5], [11, 5]], [[11, 5], [11, 5]]]
        self.assertEqual(a.policy(rows, 32, True), ((0, 1), 22, 32 * 22))
        self.assertEqual(a.policy(rows, 32, False), ((1,), 23, 32 * 22))
