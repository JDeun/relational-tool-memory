import unittest

import rtm_repair_memodaydory_yellowhammer as y


class Channels(unittest.TestCase):
    def test_symmetry(self):
        self.assertEqual(y.benefit(y.Q(1, 2), y.Q(3, 4), y.Q(3, 4)), y.Q(3, 4))
        self.assertEqual(y.benefit(y.Q(2, 3), 1, 0), y.Q(2, 3))
        self.assertEqual(y.infer(1, 0), (1, None))
