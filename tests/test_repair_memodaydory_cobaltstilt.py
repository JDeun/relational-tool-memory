import unittest

import rtm_repair_memodaydory_cobaltstilt as m


class Rank(unittest.TestCase):
    def test_break(self):
        self.assertEqual(m.study(), ["-1/6", 648])
