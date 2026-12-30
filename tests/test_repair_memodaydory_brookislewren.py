import unittest

import rtm_repair_memodaydory_brookislewren as b


class Design(unittest.TestCase):
    def test_score(self):
        s = 208156001
        t = b.fast.gate.a.c.fit(s + 50)
        for k in [0, 1, 4, 7]:
            trial = b.trial(s + 100 * k, k, t, b.fast.sensor.learn(s), 48)
            info = trial["info"]
            self.assertEqual(len(info["calibration"]), 10)
            self.assertEqual(info["echo"][8:10], [128, 16])
            for j in (0, 5):
                _, _, n, h, m = info["calibration"][j : j + 5]
                self.assertLessEqual(h, n)
                self.assertLessEqual(m, 8)
                self.assertLessEqual(n, info["fees"][2])
