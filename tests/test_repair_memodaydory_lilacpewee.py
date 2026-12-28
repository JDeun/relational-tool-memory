import unittest

import rtm_repair_memodaydory_lilacpewee as a


class Laws(unittest.TestCase):
    def test_inverse(self):
        self.assertEqual(a.exact(), 64)
        self.assertIsNone(a.inverse(0, 0, 0))
        self.assertLess(max(a.trial(112799001)), 1e-10)
