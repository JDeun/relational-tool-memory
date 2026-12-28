import unittest

import rtm_repair_memodaydory_springwren as s


class Paths(unittest.TestCase):
    def test_roles(self):
        for i in range(48):
            r = s.infer(0.8 * s.DIR[i], 10**7)
            self.assertEqual(r, (s.ENV[i], s.MID[i], s.ENV[i], s.MID[i], 0))

    def test_missing(self):
        data = s.study([441])[0]
        for m, results in data.items():
            for a in results:
                self.assertEqual(sum(a[2:5]), 32, m)
                self.assertEqual(sum(a[5:8]), 32, m)
