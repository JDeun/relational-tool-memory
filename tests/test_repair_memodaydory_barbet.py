import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_barbet as b


class BarbetTest(unittest.TestCase):
    def test_hand_likelihood_with_different_device_law(self):
        params = (Q(1, 3), Q(2, 3), Q(1, 5), Q(4, 5))
        q = Q(2, 5)
        errors = (Q(1, 3), Q(1, 5), Q(2, 5))
        fee = Q(1, 30)
        scores = b.latent(params, q, errors, fee)
        self.assertEqual(scores, b.evaluate(b.affine(params, errors, fee), q))
        self.assertEqual(scores[:2], (Q(13, 25), Q(12, 25)))
        self.assertEqual(scores[3], Q(1, 2))
        self.assertEqual(scores[7], Q(17, 30))
        for offset in (2, 6, 10):
            self.assertEqual(scores[offset], scores[0] - fee)
            self.assertEqual(scores[offset + 3], scores[1] - fee)
            self.assertEqual(scores[offset + 1] + scores[offset + 2], 1 - 2 * fee)

    def test_three_lines_with_a_singleton_priority_winner(self):
        # Abstract lines, deliberately independent of the device generator.
        lines = ((Q(1, 2), Q(0)), (Q(1), Q(-1)), (Q(0), Q(1)))
        regions, counts = b.compile_table(lines)
        self.assertEqual(counts["singleton_regions"], 1)
        self.assertEqual([r.plan for r in regions], [1, 0, 2])
        self.assertEqual(b.lookup(regions, Q(1, 2)), 0)
        self.assertEqual(b.replay(regions, Q(1, 6)), (1, 2))
        self.assertEqual(b.replay(regions, Q(5, 6)), (2, 1))
        self.assertFalse(regions[-1].left)
        self.assertFalse(regions[0].right)
        with self.assertRaises(ValueError):
            b.lookup(regions, Q(-1, 3))

    def test_coincident_and_dominated_lines(self):
        lines = ((Q(0), Q(1)), (Q(0), Q(1)), (Q(2), Q(0)), (Q(1), Q(-2)))
        regions, counts = b.compile_table(lines)
        self.assertEqual(counts["crossings"], 1)
        self.assertEqual(regions, [b.Segment(Q(0), Q(1), True, True, 2)])
        self.assertEqual(b.category(regions), ("source_only", False))

    def test_prior_endpoints_are_not_discarded(self):
        regions, _ = b.compile_table(((Q(0), Q(0)), (Q(0), Q(2))))
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0], b.Segment(Q(0), Q(0), True, True, 0))
        self.assertEqual(b.lookup(regions, Q(1, 1001)), 1)
        self.assertEqual(b.lookup(regions, Q(1)), 1)

    def test_observation_reuse_and_categories(self):
        self.assertEqual(b.transition(0, 1), "stop_bit_change")
        self.assertEqual(b.transition(0, 3), "start_probe")
        self.assertEqual(b.transition(3, 4), "same_probe_new_table")
        self.assertEqual(b.transition(3, 7), "switch_probe")
        self.assertEqual(b.transition(7, 0), "drop_probe")
        regions = [
            b.Segment(Q(0), Q(1, 3), True, True, 0),
            b.Segment(Q(1, 3), Q(2, 3), False, False, 7),
            b.Segment(Q(2, 3), Q(1), True, True, 1),
        ]
        self.assertEqual(b.category(regions), ("commands_only", True))


if __name__ == "__main__":
    unittest.main()
