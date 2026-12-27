import unittest

import rtm_repair_memodaydory_ravenwing as r


class OneEdit(unittest.TestCase):
    def test_dormant(self):
        self.assertEqual(r.formula([0] * 7, 2, True), 9)
        self.assertEqual(len(r.kept([0, 1, 0], 2, True)), 4)

    def test_back(self):
        self.assertEqual(r.kept([0] * 3, 2, False), {(1, 0), (2, 0)})
