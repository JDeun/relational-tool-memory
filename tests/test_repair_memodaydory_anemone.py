import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_anemone as f


class Anemone(unittest.TestCase):
    def test_round_per_add(self):
        self.assertEqual(f.sum32((2**24, 1, -(2**24))), 0.0)

    def test_complementary_prior(self):
        out = f.read(f.ZERO)
        self.assertEqual(out.scores[:3], (Q(1, 2),) * 3)
        self.assertEqual(out.decisions, (0,) * 5)

    def test_likelihood_update(self):
        log = ((4, 1), (2, 0))
        self.assertEqual(f.read(f.replay(log)).scores[4], Q(1, 2))
        self.assertEqual(f.read(f.replay(log)).scores[2], Q(1, 4))

    def test_exponent_swap(self):
        a, b = (2, 1), (3, 1)
        count = f.replay((a, b))
        self.assertEqual(f.revise(count, a, None), f.replay((b,)))
        self.assertEqual(f.revise(count, a, b), f.replay((b, b)))

    def test_fixed_suffix(self):
        entry = (4, 1)
        log = (entry, (3, 0), (4, 0))
        self.assertEqual(
            f.edit(log, 0, f.replacement(entry, "source")), ((0, 1), (3, 0), (4, 0))
        )
        self.assertEqual(f.edit(log, 0, None), log[1:])

    def test_controlled_float(self):
        state = f.step32(f.INITIAL, (1, 0))
        self.assertEqual(f.read(state, True).scores[1], 0.25)
        restored = f.revise32(state, (1, 0), None)
        self.assertEqual(f.bits(restored), f.bits(f.INITIAL))

    def test_negative_count(self):
        with self.assertRaises(ValueError):
            f.masses((-1,) * 8)

    def test_exact_and_float_comparison(self):
        counts = f.Counter()
        f.compare(counts, f.read(f.INITIAL, True), f.read(f.ZERO))
        self.assertEqual(counts["state_bits_equal"], 1)
        self.assertEqual(counts["decision_mismatches"], 0)
