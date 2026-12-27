import unittest

import rtm_repair_memodaydory_fieldlark as f


class Tables(unittest.TestCase):
    def test_joint(self):
        self.assertEqual(len(f.families(1)), 8)
        self.assertEqual(len(f.families(3)), 16)
        self.assertEqual(f.required([(1, 1, 1, 1), (1, 1, 1, 0)]), 1)
