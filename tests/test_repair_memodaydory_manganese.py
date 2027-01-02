"""Small hand-counted cases for MANGANESE."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_manganese as m


class TestManganese(unittest.TestCase):
    def test_counts_include_both_orderings(self):
        self.assertEqual(m.count_mass(2, 1, F(3, 4)), F(3, 8))
        self.assertEqual(m.count_mass(4, 2, F(1, 4)), F(27, 128))
        self.assertEqual(m.count_mass(0, 0, F(5, 6)), 1)

    def test_first_record(self):
        self.assertEqual(next(m.keys()), [0, 0, 0, 0, 0, -2, -1, -1])
        self.assertEqual(m.TRUTHS[1], (-1, -1, 1))

    def test_single_world_with_positive_controls(self):
        key = [4, 1, 1, 1, 1, 2, 1, 1]
        expected = F(21, 256) * F(3, 4) ** 7 * F(5, 6) * F(7, 8) ** 2
        self.assertEqual(m.world_mass(key, 1, 1, 1, 1, 1), expected)

    def test_switching_device_flips_only_n_c_and_y(self):
        same = m.world_mass([4, 1, 1, 1, 1, -2, 1, -1], -1, 1, 1, -1, 1)
        flipped = m.world_mass([0, 1, 1, 1, 0, -2, -1, -1], -1, -1, 1, -1, 1)
        self.assertEqual(same, flipped)

    def test_balanced_counts(self):
        # N and X ties leave the prior on the latent worlds intact.
        cells = m.joint_masses([2, 0, 0, 0, 0, 0, 1, 1])
        self.assertEqual(sum(cells), F(81, 4096))
        self.assertEqual(cells[-1], F(81, 1024) * F(11, 32) * F(7, 32))
