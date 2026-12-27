import unittest

import rtm_repair_memodaydory_silverside as f


class Silverside(unittest.TestCase):
    def test_equivalence(self):
        groups = f.partition(["red", "blue", "red", "green"])
        self.assertEqual(groups, [[0, 2], [1], [3]])
        self.assertTrue(f.constant(groups, [1, 2, 1, 3]))
        self.assertFalse(f.constant(groups, [1, 2, 2, 3]))

    def test_connectivity(self):
        c = f.graph(7, ((0, 2), (6, 5), (4, 1), (2, 1)))
        self.assertEqual(c[0], c[4])
        self.assertNotEqual(c[0], c[6])
        self.assertEqual(len(set(c)), 3)

    def test_toy_channel(self):
        self.assertEqual(f.inverse_check(2, 5, 2), [25, 10, 4])

    def test_alias_channel(self):
        with self.assertRaises(ValueError):
            f.inverse_check(2, 2, 2)

    def test_encoding(self):
        self.assertEqual(f.code((-1, 1, 1, -1)), 9)
