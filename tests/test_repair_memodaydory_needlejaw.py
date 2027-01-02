import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_needlejaw as f


class Transcripts(unittest.TestCase):
    def test_tv_different_support(self):
        self.assertEqual(f.distance({"x": Q(1)}, {"x": Q(2, 3), "y": Q(1, 3)}), Q(1, 3))

    def test_unreachable(self):
        with self.assertRaises(ValueError):
            list(f.leaves((-1, 2, 1)))

    def test_prefix(self):
        self.assertEqual(
            list(f.leaves((2, -1, 3))), [((2, 0),), ((2, 1), (3, 0)), ((2, 1), (3, 1))]
        )

    def test_hand_components(self):
        self.assertEqual(f.component(((3, 1),), True), Q(1, 8))
        self.assertEqual(f.component(((0, 1),), False), Q(5, 16))

    def test_toy_prior(self):
        self.assertEqual(sum(f.kernel(Q(1, 2), ((3, 1),))), Q(17, 64))

    def test_summary(self):
        values = f.summarize([{"tv": Q(1, 3)}, {"tv": Q(0)}])
        self.assertEqual(values["min_tv"], 0)
        self.assertEqual(values["zero"], 1)
