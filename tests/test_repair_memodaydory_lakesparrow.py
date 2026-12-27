import unittest

import rtm_repair_memodaydory_lakesparrow as l


class Limit(unittest.TestCase):
    def test_upper(self):
        pos, neg = l.signs(8, l.Q(1, 2), l.Q(0), (9,))[0]
        self.assertEqual(pos, neg)
        self.assertLessEqual(pos + neg, l.Q(1, 9))
