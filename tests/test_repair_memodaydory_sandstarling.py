import unittest

import rtm_repair_memodaydory_sandstarling as s


class Scan(unittest.TestCase):
    def test_suffix(self):
        self.assertEqual(s.path(0, (1, 1, 1))[-1], s.Q(1, 455))
        self.assertEqual(s.path(12, (1, 1, 1))[-1], 1)
        self.assertTrue(all(p == 1 for p in s.null(s.Q(1))))
        self.assertLessEqual(max(s.null(s.Q(1, 455))), s.LEVEL)
