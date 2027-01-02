import unittest

from rtm_repair_memodaydory_bison import learn, offset


class Counts(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual([offset([2, 0, 2], i) for i in range(4)], [0, 0, 2, 2])
        with self.assertRaises(ValueError):
            offset((1, 1), 2)

    def test_distinct(self):
        rows = learn([(1, 0, 2), (1, 0, 2), (0, 0, 2), (1, 1, 3)])
        self.assertEqual(rows[4], [0, 0, 2, 0])
        self.assertEqual(rows[0], [0, 0, 1, 0])
        self.assertEqual(rows[5], [0, 0, 0, 1])
        self.assertEqual(sum(map(sum, rows)), 4)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            learn([(0, -1, 1)])
