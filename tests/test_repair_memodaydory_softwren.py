import unittest

import rtm_repair_memodaydory_softwren as s


class Exact(unittest.TestCase):
    def test_census(self):
        self.assertEqual(s.audit(32)["upper"], 0)
        self.assertEqual(s.audit(17)["upper"], 3)
        self.assertEqual(s.miss(17, 1), s.Q(15, 32))

    def test_law(self):
        for n in range(6):
            self.assertEqual(sum(s.hg(5, 2, n, k) for k in range(3)), 1)
