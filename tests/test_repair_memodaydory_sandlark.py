import unittest

import rtm_repair_memodaydory_sandlark as s


class Fixed(unittest.TestCase):
    def test_tie(self):
        a = s.compare(s.Q(3, 4), s.Q(1, 4), s.Q(3, 4))
        self.assertTrue(a["flips"])
        self.assertEqual(a["loss"], "0")
