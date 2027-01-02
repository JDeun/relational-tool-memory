import unittest

import rtm_repair_memodaydory_cedarrail as r


class Strata(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(r.wrong(3), r.Q(22, 512))
        self.assertEqual(r.passrate(4, 1, 4, 1), r.Q(7**3, 8**4))
        self.assertEqual(r.check(4, 0, 1)[0], r.check(4, 0, 1)[2])
        self.assertEqual(r.check(4, 28, 1)[3], r.passrate(32, 4, 32, 1))
