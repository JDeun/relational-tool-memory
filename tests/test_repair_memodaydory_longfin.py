import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_longfin as f


class Longfin(unittest.TestCase):
    def test_zero_positive(self):
        self.assertEqual(f.signs((-1, Q(), Q(1, 8))), (-1, 1, 1))

    def test_small_repeat(self):
        obs = ((1, 0, 0), 1)
        mean, cov = f.batch((obs, obs))
        self.assertEqual(mean, (Q(2, 3), 0, 0))
        self.assertEqual(cov[0][0], Q(1, 3))

    def test_mixed_observation(self):
        sample = ((0, 1, 1), -1)
        state = f.revise(f.PRIOR, sample)
        self.assertEqual(state[0], (0, Q(-1, 3), Q(-1, 3)))
        self.assertEqual(state[1][1][2], Q(-1, 3))
        self.assertEqual(f.revise(state, sample, remove=True), f.PRIOR)

    def test_invalid_removal(self):
        with self.assertRaises(ValueError):
            f.revise(f.PRIOR, ((1, 0, 0), 1), remove=True)

    def test_reconstruct_fixture(self):
        history = (((1, 0, 1), 2), ((1, 1, 0), -2))
        state = f.batch(history)
        values = tuple(
            f.dot(q, f.batch((*history, obs))[0]) for obs in f.OBS for q in f.QUERIES
        )
        self.assertEqual(f.recover(f.matvec(f.QUERIES, state[0]), values), state)

    def test_class_histogram(self):
        self.assertEqual(f.classes([1, 2, 1, 3])["multiplicity"], {1: 2, 2: 1})
        self.assertEqual(f.classes([4, 4])["bits_fixed_width"], 0)
