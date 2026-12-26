"""Hand checks of special priors and the two different notions of ties."""

import unittest

import rtm_repair_memodaydory_thorium as t


class TestThorium(unittest.TestCase):
    def test_votes_include_split_permutations(self):
        weights = (0, 0, 0, 20)
        self.assertEqual(
            t.truth_masses(weights, (0, 1, 1))[1, 1, 1], 6 * 7 * 20 * 7 * 7
        )
        self.assertEqual(t.truth_masses(weights, (-2, 1, 1))[1, 1, 1], 7 * 20 * 7 * 7)

    def test_alignment_beats_opposing_signal(self):
        weights = (0, 0, 20, 0)
        case = (2, 1, -1)
        mode, flags = t.assess(t.truth_masses(weights, case))
        self.assertEqual(mode, (1, 1, -1))
        self.assertTrue(flags["joint_tie"])
        self.assertEqual(t.decode(weights, case), mode)

    def test_same_k_different_a(self):
        x = (4, 2, 7, 7)
        y = (4, 5, 4, 7)
        self.assertEqual(t.moments(x), (8, -2, 2))
        self.assertEqual(t.moments(y), (2, 4, 2))
        for prior, a in ((x, -1), (y, 1)):
            case = (0, 1, 1)
            mode, flags = t.assess(t.truth_masses(prior, case))
            self.assertEqual(mode[0], a)
            self.assertFalse(flags["joint_tie"])
            self.assertEqual(t.decode(prior, case), mode)

    def test_tie_without_conflict(self):
        prior = (5, 5, 5, 5)
        case = (0, 1, -1)
        mode, flags = t.assess(t.truth_masses(prior, case))
        self.assertEqual(mode, (1, 1, -1))
        self.assertTrue(flags["joint_tie"])
        self.assertTrue(flags["marginal_tie"])
        self.assertFalse(flags["conflict"])
        self.assertEqual(t.decode(prior, case), mode)

    def test_real_conflict(self):
        cells = {(1, 1, 1): 3, (-1, -1, 1): 3, (-1, 1, 1): 1}
        selected, flags = t.assess(cells)
        self.assertEqual(selected, (1, 1, 1))
        self.assertTrue(flags["conflict"])

    def test_other_mode_can_reach_average(self):
        cells = {(1, 1, 1): 4, (-1, -1, 1): 4, (-1, 1, 1): 1, (1, 1, -1): 2}
        _, flags = t.assess(cells)
        self.assertFalse(flags["conflict"])
        self.assertTrue(flags["selected_misses_average"])
