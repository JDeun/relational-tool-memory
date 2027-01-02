import unittest

import rtm_repair_memodaydory_hoplo as h


class Check(unittest.TestCase):
    def test_truth_tables(self):
        self.assertEqual(h.depth([0]), 0)
        self.assertEqual(h.depth([0, 0, 0, 0]), 0)
        self.assertEqual(h.depth([0, 1, 0, 1]), 1)
        self.assertEqual(h.depth([0, 1, 1, 0]), 2)
        self.assertEqual(h.depth([0, 1, 2, 3]), 2)
        with self.assertRaises(ValueError):
            h.depth([0, 0, 0])

    def test_mux(self):
        self.assertEqual(h.depth([0, 0, 1, 1, 0, 1, 0, 1]), 2)

    def test_fill(self):
        self.assertEqual(
            h.fill(((1,), (), (-1, -1)), (-1, 1, 1)), ((1, -1), (1, 1), (-1, -1))
        )
        with self.assertRaises(ValueError):
            h.fill(((-1, -1),), (1,))
