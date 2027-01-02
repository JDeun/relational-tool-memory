import unittest

import rtm_repair_memodaydory_songheron as s


class Other(unittest.TestCase):
    def test_change(self):
        a = (1,) * 6
        d, z = s.row(a, a)
        self.assertEqual(s.row((-1,) * 6, a), (-d, z))

    def test_total(self):
        self.assertEqual(s.accuracy(s.DEN), s.Q(3, 4))
