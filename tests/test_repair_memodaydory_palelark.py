import unittest

import rtm_repair_memodaydory_palelark as p


class Bypass(unittest.TestCase):
    def test_symmetry(self):
        self.assertEqual(
            p.signature((0, 0), (0, 1, 7), False), p.signature((0, 7), (0, 1, 7), False)
        )

    def test_clear(self):
        self.assertEqual(p.read((3, 1), 1), 5)
        self.assertEqual(p.read((3, 1), 9), 5)
        self.assertEqual(p.read((3, 1), 11), 0)
