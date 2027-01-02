"""Hand-counted toy laws for the independent triple oracle."""

import unittest
from fractions import Fraction

from rtm_repair_memodaydory_tri_oracle import oracle, risk


class TestTriOracle(unittest.TestCase):
    def test_orientation_and_polarity(self):
        probs = oracle(4, 3, 1, 0, 1, 3, (2, 1, 0, 0))
        self.assertEqual(probs, (0, 0, Fraction(1, 3), 0, 0, Fraction(2, 3), 0, 0))
        self.assertTrue(all(type(value) is Fraction for value in probs))
        self.assertEqual(risk(probs, 0), (1, 0))
        self.assertEqual(risk(probs, 1), (0, 0))

    def test_independent_is_uniform_over_masks(self):
        # Of the ten masks, three cover neither low bit, three each cover
        # just one specific low bit, and one covers both. q=1 reverses all.
        probs = oracle(4, 1, 0, 0, 1, 2, (0, 0, 7, 0))
        self.assertEqual(
            probs, tuple(Fraction(i, 20) for i in (3, 3, 3, 1, 1, 3, 3, 3))
        )
        self.assertEqual(risk(probs, 0), (Fraction(2, 5), Fraction(9, 40)))
        self.assertEqual(risk(probs, 1), (Fraction(3, 5), Fraction(9, 40)))

    def test_disjoint_swap(self):
        probs = oracle(4, 3, 0, 4, 8, 12, (0, 0, 0, 1))
        self.assertEqual(probs, (0, 0, 0, 0, 0, 0, 1, 0))
        self.assertIsNone(risk(probs, 0))
        one = Fraction(1, 3)
        self.assertEqual(
            oracle(4, 1, 1, 2, 4, 8, (0, 0, 0, 1)), (0, 0, 0, one, 0, one, one, 0)
        )

    def test_repeated_inputs_and_mass_overlap(self):
        # At zero both modes retaining polarity agree. Half the independent
        # mass coincides as well. The target and both checks are identical.
        probs = oracle(4, 1, 0, 0, 0, 0, (3, 2, 4, 1))
        self.assertEqual(probs, (Fraction(3, 5), 0, 0, 0, 0, 0, 0, Fraction(2, 5)))
        self.assertEqual(probs, oracle(4, 1, 0, 0, 0, 0, (30, 20, 40, 10)))
        self.assertEqual(risk(probs, 0), (0, 0))
        self.assertEqual(risk(probs, 1), (1, 0))
        reveal = oracle(5, 12, 1, 0, 5, 5, (3, 2, 4, 1))
        self.assertEqual(sum(reveal), 1)
        for first in (0, 1):
            prior, residual = risk(reveal, first)
            self.assertGreater(prior * (1 - prior), 0)
            self.assertEqual(residual, Fraction(0))
            self.assertIs(type(residual), Fraction)

    def test_no_information_from_duplicate_first(self):
        probs = oracle(4, 1, 0, 7, 2, 7, (1, 0, 2, 3))
        for first in (0, 1):
            prior, residual = risk(probs, first)
            self.assertEqual(residual, prior * (1 - prior))

    def test_high_bit_retained(self):
        high = 1 << 63
        probs = oracle(64, high + 1, 0, 1, high, 1 + high, (1, 0, 0, 0))
        self.assertEqual(probs[6], 1)
        self.assertIsNone(risk(probs, 0))

    def test_invalid_law(self):
        args = [4, 1, 0, 0, 1, 2, (1, 1, 1, 1)]
        for k, value in (
            (0, 3),
            (0, 65),
            (1, 0),
            (1, 7),
            (1, 16),
            (2, True),
            (2, 2),
            (3, -1),
            (4, 16),
            (5, False),
            (6, (0, 0, 0, 0)),
            (6, (-1, 2, 0, 0)),
            (6, (1, 2, 3)),
            (6, (1, 2, 0, 0.5)),
            (6, (True, 0, 0, 1)),
        ):
            bad = args.copy()
            bad[k] = value
            with self.subTest(k=k, value=value), self.assertRaises(ValueError):
                oracle(*bad)

    def test_invalid_conditioning(self):
        for values in ([0] * 8, [1] * 7, [1.0] + [0] * 7, [2, -1] + [0] * 6):
            with self.assertRaises(ValueError):
                risk(values, 0)
        with self.assertRaises(ValueError):
            risk([1] + [0] * 7, 2)
