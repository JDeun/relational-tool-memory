import unittest

import rtm_repair_memodaydory_leafjay as t


class Masks(unittest.TestCase):
    def test_fixed(self):
        self.assertEqual(t.a.labels([(2, 0, 0, 0)] * 3), (0, 0, 0))
