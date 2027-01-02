import unittest

import rtm_repair_memodaydory_threadfin as f


class Threadfin(unittest.TestCase):
    def test_two_bits(self):
        self.assertEqual(f.supersets([3, 1, 5, 6]), [15, 7, 11, 6])

    def test_shape(self):
        with self.assertRaises(ValueError):
            f.supersets([1, 2, 3])

    def test_hand_difference(self):
        freq = f.frequency((0,) * 8 + (1,) * 7 + (9,) * 6)
        diff = f.differences(freq)
        self.assertEqual(diff, (-1, 0, 0, 0, 6, 0, 0, 0))
        self.assertEqual(f.adjust(diff, 0, -1), (0, 0, 0, 0, 6, 0, 0, 0))

    def test_optimal_tie(self):
        outcomes = f.choices(
            (0, 0, 4, 3, 2, 3, 4, 5), (2, 6, 4, 1, 4, 0, 1, 0), (4,) * 16
        )
        self.assertEqual(outcomes[3]["worst_tie"], 4)
        self.assertEqual(outcomes[3]["unavoidable"], 0)

    def test_subset_identifier(self):
        self.assertEqual(f.encode((1, -1, 1, -1)), 5)
