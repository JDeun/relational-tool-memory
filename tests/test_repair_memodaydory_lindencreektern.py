import unittest

import rtm_repair_memodaydory_lindencreektern as c


class Check(unittest.TestCase):
    def test_negative(self):
        self.assertAlmostEqual(
            c.branch(0.8125, 0.25, 0.75, 1.0, 0.25, 0.5, 0.25), -0.09375
        )
        self.assertAlmostEqual(
            c.branch(0.8125, 0.75, 1.0, 0.75, 0.25, 0.5, 0.25), -0.09375
        )

    def test_trial(self):
        s = 218356001
        row = c.trial(s + 400, 4, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), 96)
        v = row["info"]["offer"]
        self.assertEqual(len(v), 8)
        self.assertEqual(len(row["info"]["unseen"]), 40)
        self.assertEqual(row["scores"]["lockedfree"], row["scores"]["protected"])
