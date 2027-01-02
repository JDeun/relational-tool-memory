import unittest

import rtm_repair_memodaydory_tuftedlark as t


class Shift(unittest.TestCase):
    def test_delay(self):
        self.assertEqual(t.evaluate(7, t.Q(1), t.Q(0)), ["0", "0", "1", "3"])
        self.assertGreater(t.corrupt(t.LEVEL, t.Q(1, 455)), t.LEVEL)
