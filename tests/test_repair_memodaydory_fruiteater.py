"""Tiny analytic configurations only."""

import unittest

import rtm_repair_memodaydory_fruiteater as f


class FruiteaterTests(unittest.TestCase):
    def test_prior_and_validation(self):
        self.assertEqual(f.weights("", ()), (128, 64, 64))
        self.assertEqual(f.weights("V", (1,)), (128 * 25, 64 * 7, 64 * 16))
        self.assertEqual(f.analyze("V")["patterns"], 4)

    def test_identical_direction(self):
        self.assertEqual(f.regions([(2, 1, 1), (4, 2, 2)]), 2)
        self.assertEqual(f.analyze("E")["bits"], 1)

    def test_same_intersection(self):
        a, b, c = (1, 2, 1), (2, 1, 1), (3, 3, 2)
        self.assertEqual(f.intersection(a, b), f.intersection(b, c))
        self.assertEqual(f.regions([a, b, c]), 6)

    def test_three_independent_planes(self):
        self.assertEqual(f.regions([(2, 1, 1), (1, 2, 1), (1, 1, 2)]), 8)
