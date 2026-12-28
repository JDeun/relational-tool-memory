import unittest

import rtm_repair_memodaydory_dewtern as t


class Reset(unittest.TestCase):
    def test_equal(self):
        result = t.solve((t.Q(1, 5), t.Q(1, 2), t.Q(1, 2)))
        self.assertEqual(result["given_both"], [t.Q(1, 2), t.Q(1, 2), t.Q(4, 5)])
