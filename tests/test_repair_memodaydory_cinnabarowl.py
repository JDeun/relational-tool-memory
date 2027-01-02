import unittest

import rtm_repair_memodaydory_cinnabarowl as m


class Moments(unittest.TestCase):
    def test_root(self):
        self.assertEqual(m.root(m.Q(25, 81)), m.Q(5, 9))

    def test_copied(self):
        p = m.oracle((4, 2, 3), (8, 11, 12, 9), (0,))
        self.assertEqual(len(p), 32)
        self.assertEqual(sum(p.values()), 1)
