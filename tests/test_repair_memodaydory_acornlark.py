import unittest

import rtm_repair_memodaydory_acornlark as a


class Recovery(unittest.TestCase):
    def test_ratio(self):
        p = a.solve([-a.Q(1, 2)] * 12, [a.Q(0)] * 12, [a.Q(1, 4)] * 12)
        self.assertEqual(p, [a.Q(1, 3)] * 13)
