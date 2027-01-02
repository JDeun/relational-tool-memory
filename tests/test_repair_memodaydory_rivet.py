import unittest
from fractions import Fraction

import rtm_repair_memodaydory_rivet as r


class RivetTest(unittest.TestCase):
    def test_push_withdraw_and_reapply(self):
        q = (1, 2, 3, 4)
        self.assertEqual(r.push(q, (0, 1, 0), 3), (1, 0, 3, 6))
        p = r.push(q, (0, 0, 1), 3)
        target = r.push(q, (0, 0, 1), 1)
        self.assertEqual((p, target), ((1, 0, 2, 7), (1, 4, 2, 3)))
        r.verify(p, target, 3, 1, 4)
        r.verify(p, p, 3, 1, 0)
        with self.assertRaises(AssertionError):
            r.verify(p, target, 3, 1, 3)

    def test_integer_scale_against_bitwise_rewards(self):
        p = (4, 1, 2, 5)
        d = sum(p)
        scores = r.utilities(p)
        for a in range(4):
            hits = sum(x * (2 - (a ^ i).bit_count()) for i, x in enumerate(p))
            h, j = Fraction(hits, 2 * d), Fraction(p[a], d)
            for name, expected in (("H", h), ("J", j), ("balanced", (h + j) / 2)):
                self.assertEqual(Fraction(scores[name][a], 4 * d), expected)

    def test_one_mode_only(self):
        q = (3, 1, 4, 2)
        self.assertEqual(r.solo(q, (0, 1, 1), 0), (5, 0))
        self.assertEqual(r.solo(q, (0, 1, 1), 1), (7, 1))
        self.assertEqual(r.solo(q, (0, 0, 1), 1), (6, 1))
        self.assertEqual(r.solo(q, (0, 1, 0), 1), (3, 0))
        for second in ((0, 0, 1), (0, 1, 0)):
            p = r.push(q, second, 1)
            self.assertEqual(r.solo(q, (0, 1, 1), 0).numerator, r.positives(p, 2))
            self.assertEqual(r.solo(q, second, 1).numerator, r.positives(p, 1))

    def test_primary_ties(self):
        p = (3, 2, 1, 4)
        self.assertEqual(r.decisions(p)["H"], (3, 0))  # J breaks the H tie.
        self.assertEqual(r.decisions((4, 1, 4, 3))["J"], (2, 0))  # H breaks the J tie.
        for decision in r.decisions((1, 1, 1, 1)).values():
            self.assertEqual(decision, (0, 0))

    def test_strict_certificates_and_tie_partition(self):
        for name, threshold in (("H", 4), ("J", 8), ("balanced", 6)):
            stats = {key: r.counts() for key in ("all", "uniqueBoth", "tiedEither")}
            boundary = r.Decision(0, threshold)
            self.assertEqual(
                r.record(stats, name, boundary, r.Decision(1, 0), 2, 1),
                ("otherOnly", False),
            )
            self.assertEqual(stats["tiedEither"]["certified"], 0)
            r.record(stats, name, r.Decision(0, threshold + 1), boundary, 2, 1)
            self.assertEqual(stats["uniqueBoth"]["certified"], 1)
            self.assertEqual(stats["all"]["violations"], 0)
            self.assertEqual(stats["all"]["cases"], 2)

    def test_direction_masks(self):
        self.assertEqual(r.change(2, 2, 1), "none")
        self.assertEqual(r.change(2, 3, 1), "correctedOnly")
        self.assertEqual(r.change(2, 3, 2), "otherOnly")
        self.assertEqual(r.change(2, 1, 2), "both")

    def test_unique_joint_change_with_unchanged_other_marginal(self):
        p = (3, 0, 4, 5)
        target = r.move(p, 3, 1, 2)
        self.assertEqual(r.positives(p, 1), r.positives(target, 1))
        before, after = r.decisions(p)["J"], r.decisions(target)["J"]
        self.assertEqual((before, after), ((3, 4), (2, 4)))
        stats = {key: r.counts() for key in ("all", "uniqueBoth", "tiedEither")}
        self.assertEqual(r.record(stats, "J", before, after, 2, 2), ("otherOnly", True))
        self.assertEqual(stats["uniqueBoth"]["otherOnly"], 1)
