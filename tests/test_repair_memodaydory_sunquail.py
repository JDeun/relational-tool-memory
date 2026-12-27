import unittest

import rtm_repair_memodaydory_sunquail as s


class Chronology(unittest.TestCase):
    def test_symmetry(self):
        v = (1, -1, -1, 1, 1, 1)
        self.assertEqual(s.chain(v, 3), s.chain(tuple(-x for x in v), 3)[::-1])

    def test_joint(self):
        self.assertEqual(sum(s.joint((1, 2), (3, 4))), 21)
