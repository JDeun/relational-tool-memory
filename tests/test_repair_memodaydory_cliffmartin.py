import unittest

import rtm_repair_memodaydory_cliffmartin as t


class Read(unittest.TestCase):
    def test_extreme(self):
        self.assertEqual(t.read([1] * 9 + [0], 1, 8), (0, 1))
        self.assertEqual(t.read([1] * 9 + [0], 1, 20)[0], 1)
