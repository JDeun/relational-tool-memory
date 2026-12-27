import unittest

import rtm_repair_memodaydory_magpiegoose as g


class FirstAlarm(unittest.TestCase):
    def test_neutral(self):
        for w in (0, 4):
            p = g.Stop(w, n=4)
            row = g.check(p)
            self.assertEqual(len(row), 4)
            self.assertLessEqual(row[2], row[3])
            if not w:
                self.assertEqual(row[0], g.d.Plan(force=True, n=4).correct)

    def test_start(self):
        p = g.Stop(4, n=1, b=0)
        self.assertEqual(g.check(p), [g.Q(7, 8), 0, 0, 0])
