import unittest

import rtm_repair_memodaydory_coastvireo as c


class Trial(unittest.TestCase):
    def test_ceiling(self):
        row = c.trial(c.Q(1, 10))
        self.assertEqual(row["hit"]["without"], [c.Q(7, 10)] * 2 + [c.Q(9, 20)])
        self.assertEqual(row["checks"], 48)
