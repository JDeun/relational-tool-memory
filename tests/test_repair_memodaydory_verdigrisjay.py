import unittest

import rtm_repair_memodaydory_verdigrisjay as r


class Ceiling(unittest.TestCase):
    def test_basis(self):
        self.assertEqual(r.encode([3], [3, 6, 7]), {0: 0, 3: 5})
        self.assertEqual(len(list(r.forms([3, 6, 7]))), 7)
        self.assertIsNone(r.ceiling(6, 3)["example"])
