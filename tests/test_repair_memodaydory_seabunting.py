import unittest

import rtm_repair_memodaydory_seabunting as t


class Prior(unittest.TestCase):
    def test_copy(self):
        x = t.trial(t.Q(1, 16), t.Q(1, 10))
        self.assertEqual(x[2], x[3])
        self.assertEqual(x[-1], "9/10")
