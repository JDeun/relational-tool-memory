import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_archer as f


class Archer(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(f.posterior(0, 0, -1), (Q(-3, 4), Q(1)))

    def test_balanced(self):
        self.assertEqual(f.decision(2, 1, 1, -1, 1), (-1, Q(91, 128)))

    def test_complement(self):
        bias, p = f.posterior(3, 1, -1)
        self.assertEqual(f.posterior(3, 2, 1), (-bias, p))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            f.posterior(1, 2, 1)

    def test_unpaired(self):
        law, _ = f.latent(-1)
        self.assertEqual(f.replay([(None, 1), (-1, None)], law), Q(1, 4))

    def test_replay(self):
        law = {(1, 1): Q(1, 4), (-1, 1): Q(3, 4)}
        self.assertEqual(f.replay([(1, 1), (-1, 1)], law), Q(3, 16))
        self.assertEqual(f.replay([(None, 1), (-1, 1)], law), Q(3, 4))
