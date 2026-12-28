import unittest

import rtm_repair_memodaydory_stonehawk as m


class Revision(unittest.TestCase):
    def test_no_link(self):
        tr = m.a.kernel(m.Q(0), m.Q(1, 10), 2)
        one, two = m.compare(tr, (1, 1))
        self.assertNotEqual(one[0], one[1])
        self.assertEqual(two[0], two[1])
