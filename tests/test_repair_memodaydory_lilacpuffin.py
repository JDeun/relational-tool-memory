import unittest

import rtm_repair_memodaydory_lilacpuffin as l


class Probe(unittest.TestCase):
    def test_before_sensor(self):
        self.assertEqual(l.encode((0, 0, 1, 0)), (0, 1, 1, 0))
        self.assertEqual(l.encode((0, 0, 0, 1)), (0, 1, 1, 1))
        self.assertEqual(l.size(l.PANEL), 16)
