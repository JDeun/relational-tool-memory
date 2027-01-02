import unittest

import rtm_repair_memodaydory_snowpetrel as s


class Detector(unittest.TestCase):
    def test_base(self):
        a = s.Detector(0, n=4)
        self.assertEqual(a.correct, s.d.Plan(n=4, force=True).correct)
        self.assertGreaterEqual(s.Detector(8, n=4).alarm, a.alarm)

    def test_one(self):
        self.assertEqual(s.Detector(2, n=1, budget=0).alarm, 0)
