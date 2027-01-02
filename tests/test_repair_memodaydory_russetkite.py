import unittest

import rtm_repair_memodaydory_russetkite as t


class Correct(unittest.TestCase):
    def test_self(self):
        self.assertEqual(t.s.gap(t.s.WEIGHTS, t.s.WEIGHTS), 0)
