import unittest

import rtm_repair_memodaydory_peachibis as p


class Ordered(unittest.TestCase):
    def test_replay(self):
        self.assertEqual(p.study(), [["1/2", "13/41"], ["1/2", "1/2"], ["1/2", "1/2"]])
