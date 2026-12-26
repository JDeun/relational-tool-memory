"""Small hand examples. No study sweep."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_sundial as s


class SundialTests(unittest.TestCase):
    def test_bit_law(self):
        self.assertEqual(s.event(1, 1, 1, 0), 1)
        self.assertEqual(s.event(1, 1, 0, 0), 49)
        self.assertEqual(s.probe(1, 1, "Z", 1), 14)
        self.assertEqual(s.probe(1, 1, "E", 1), 8)

    def test_two_verified_events(self):
        bins = s.past_bins()
        self.assertEqual(len(bins), 6)
        self.assertEqual(sum(b["records"] for b in bins), 16)
        # F agrees with probability 11/16. E differs with probability 14/64
        # independently of p or H, even if those two are associated.
        mixed = next(b for b in bins if b["equal_F"] and b["E_sum"] == 1)
        self.assertEqual(mixed["masses"], (s.PAST_DEN * 77 // 512,) * 3)
        self.assertEqual(s.merge_mixed(bins)[-1], (s.PAST_DEN * 14 // 64,) * 3)

    def test_histogram_multiplicity(self):
        masses = [(1, 2, 3), (3, 2, 1)]
        self.assertEqual(
            list(s.posteriors(2, masses)), [(1, 4, 9), (6, 8, 6), (9, 4, 1)]
        )
        self.assertEqual(list(s.posteriors(0, masses)), [(1, 1, 1)])

    def test_probe_shares_polarity_with_target(self):
        # At sigma zero, F is independent of E. Two E=1 observations
        # have probability (1 + 49)/128, and F=0 has probability 1/2.
        _, middle, _ = s.future((("E", 1),))
        self.assertEqual(Fraction(middle[1], s.FUTURE_DEN), Fraction(25, 128))
        self.assertEqual(sum(middle), s.FUTURE_DEN // 2)

    def test_reward_and_cost(self):
        masses = (1, 1, 1, 1)
        self.assertEqual(s.stop(masses, "joint", 0, 2), (4, 1, 8, 184))
        self.assertEqual(s.stop(masses, "F", 0, 0), (4, 2, 0, 256))

    def test_ties(self):
        self.assertEqual(s.map_index((4, 4, 1)), 0)
        self.assertEqual(s.map_index((2, 3, 3)), 1)
        first = ((2, 1, 0, 128),) * 3
        second = ((4, 0, 0, 128),) * 3
        child = ([((2, 1, 64, 64),) * 3], [])
        node = ([first, second], [(child, child)])
        self.assertEqual(s.plan(node, (1, 1, 1)), first)

    def test_adaptive_children_have_separate_answers(self):
        def answer(hits):
            return ((2 * hits, hits, 2, 128 * hits - 2),) * 3

        left = ([answer(2), answer(0)], [])
        right = ([answer(0), answer(2)], [])
        node = ([((4, 2, 0, 256),) * 3], [(left, right)])
        self.assertEqual(s.plan(node, (1, 2, 3)), ((8, 4, 4, 508),) * 3)


if __name__ == "__main__":
    unittest.main()
