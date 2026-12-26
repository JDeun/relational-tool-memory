"""Hand checks for the one-probe FATHOM calculation."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_fathom as f


class FathomTests(unittest.TestCase):
    def test_split_event_likelihoods(self):
        # At sigma=+1, the signs of F and Z have correlation -9/64.
        # Both marginals are fair, so the 00 cell has mass 55/256.
        same = tuple(f.s.PAST_DEN * k // 256 for k in (73, 64, 55))
        other = same[::-1]
        self.assertEqual(f.split_masses(), [same, other, other, same])

    def test_signed_oracle_and_neutral_exception(self):
        node = f.one_probe("F")
        for i, sigma in enumerate((-1, 0, 1)):
            z_hits = sum(
                max(sum(row[:2]), sum(row[2:]))
                for row in (f.s.future((("Z", b),))[i] for b in (0, 1))
            )
            self.assertEqual(
                Fraction(z_hits, f.s.FUTURE_DEN), Fraction(64 + 9 * abs(sigma), 128)
            )
            weights = tuple(int(j == i) for j in range(3))
            scores = f.mean_policy(node, weights)
            f.check_f(weights, scores)
            hit = Fraction(scores[i][1], f.s.FUTURE_DEN)
            self.assertEqual(hit - Fraction(1, 2), Fraction(9 * abs(sigma), 128))
            self.assertEqual(scores[i][2], f.s.FUTURE_DEN * abs(sigma))

    def test_one_ninth_tie_stops(self):
        node = f.one_probe("F")
        for total in (8, 9, 10):
            for weights in ((1, total - 1, 0), (0, total - 1, 1)):
                scores = f.mean_policy(node, weights)
                f.check_f(weights, scores)
                self.assertEqual(scores[1][2], f.s.FUTURE_DEN if total == 8 else 0)

    def test_no_second_check(self):
        _, branches = f.one_probe("joint")
        self.assertEqual(len(branches), 2)
        for branch in branches:
            for stops, children in branch:
                self.assertEqual(len(stops), 4)
                self.assertEqual(children, [])

    def test_joint_reward_before_cost(self):
        metrics = f.summarize((4, 1, 4, 188), 4)
        self.assertEqual(metrics["reward"], "3/8")
        self.assertEqual(metrics["net"], "47/128")


if __name__ == "__main__":
    unittest.main()
