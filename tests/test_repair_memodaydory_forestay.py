"""FORESTAY hand fixtures without the registered grid."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_forestay as f


class Forestay(unittest.TestCase):
    def test_noise_law(self):
        self.assertEqual(f.noise(F(1, 3)), (30, 6, 6, 6))
        self.assertEqual(f.permute((3, 2, 7, 8), 2), (7, 8, 3, 2))

    def test_small_history(self):
        masses = dict(f.histories(2, (1, 0, 0, 1)))
        self.assertEqual(masses, {(2, 0, 0, 0): 1, (1, 0, 0, 1): 2, (0, 0, 0, 2): 1})

    def test_same_marginals(self):
        joint, independent = f.smooth((1, 0, 0, 1))
        self.assertEqual(joint, (3, 1, 1, 3))
        self.assertEqual(independent, (16, 16, 16, 16))

    def test_threshold_ties(self):
        # At equal posterior masses the XOR threshold selects 1.
        self.assertEqual(f.actions((1, 1, 1, 1), 0)[0], 1)
        self.assertEqual(f.actions((3, 1, 1, 1), 0)[1], 1)
        # Tied cost never changes the previous answer.
        self.assertEqual(f.revision(0, 3, 3, 8, 1), 0)
        self.assertEqual(f.revision(1, 3, 2, 8, 4), 1)

    def test_change_loss_differs_from_error(self):
        true = (3, 2, 1, 4)
        self.assertEqual(f._actual_loss(1, 0, true, 1), 9)
        self.assertEqual(f._actual_loss(0, 0, true, 1), 11)
        self.assertEqual(f._oracle(0, true, 1), 1)

    def test_expensive_misses_can_reverse_a_correct_answer(self):
        # XOR mass 1/2 and OR mass 1 both choose one. For c=4, charging
        # a missed edit even when the old answer was right reverses it.
        self.assertEqual(f.actions((0, 1, 1, 2), 0), (1, 1, 1, 0))
