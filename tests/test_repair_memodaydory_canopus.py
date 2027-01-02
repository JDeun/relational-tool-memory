import unittest

import rtm_repair_memodaydory_canopus as c


class CanopusChecks(unittest.TestCase):
    def test_coordinate_order(self):
        self.assertEqual(c.positions(0b100101, 6), [1, 4, 6])

    def test_constant(self):
        row = c.analyze([0] * 4)
        self.assertEqual(row["one_flip_feasible"], [1, 2, 1])
        self.assertEqual(row["fixed_bits"], 0)
        self.assertEqual(row["reachable"], 1)

    def test_parity(self):
        graph = c.transitions([0, 1, 1, 0], 0)
        self.assertEqual(graph[(0, 0)], ((1, 0), (1, 0)))
        self.assertEqual(graph[(1, 0)], ((0, 0), (0, 0)))

    def test_and(self):
        row = c.analyze([0, 0, 0, 1])
        self.assertEqual(row["one_flip_feasible"], [0, 0, 1])
        self.assertEqual(row["arbitrary_feasible"], [0, 0, 1])
        self.assertEqual(row["fixed_bits"], 3)
        self.assertEqual(row["reachable"], 4)
        self.assertEqual(row["arbitrary_partition_bits"], 2)

    def test_retain_newest(self):
        labels = [0, 0, 1, 2]
        self.assertIsNone(c.transitions(labels, 2))
        row = c.analyze(labels)
        self.assertEqual(row["positions"], [2])
        self.assertEqual(row["one_flip_min_bits"], 1)
        graph = c.transitions(labels, 1)
        self.assertEqual(graph[(0, 1)], ((2, 1), (0, 0)))
        self.assertEqual(graph[(2, 1)], ((0, 1), (1, 0)))

    def test_irrelevant_coordinate(self):
        row = c.analyze([0, 0, 0, 0, 0, 0, 1, 1])
        self.assertEqual(row["positions"], [1, 2])
        self.assertEqual(row["arbitrary_feasible"], [0, 0, 1, 1])
        self.assertEqual(row["minimum_partition"]["arbitrary"], 4)

    def test_bad_mask(self):
        with self.assertRaises(ValueError):
            c.transitions([1, 0], 2)
