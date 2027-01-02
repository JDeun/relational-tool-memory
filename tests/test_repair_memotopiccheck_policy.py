import unittest

import rtm_repair_memotopiccheck_policy as p


class CheckArms(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(p.ARMS)), 15)
        self.assertEqual(len(set(p.SIGNALS)), 7)
        self.assertEqual(p.SIGNALS[0], "slotProbability")
        self.assertEqual(p.ARMS[:3], ("slot", "external", "off"))
        self.assertEqual(p.ARMS[-2], "slotRule")
