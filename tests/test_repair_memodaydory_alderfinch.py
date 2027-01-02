import unittest

import rtm_repair_memodaydory_alderfinch as a


class Codes(unittest.TestCase):
    def test_edits(self):
        self.assertEqual(len(set(a.edits((1,) * 6))), 12)

    def test_tie(self):
        self.assertEqual(a.classify((1, 1, 1, 1)), 0)
