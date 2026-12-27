import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_piha as p


class Hand(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(p.action(1, 1, (1, 1)), 0)
        self.assertEqual(p.action(1, 1, (33, 31)), 0)
        self.assertEqual(p.action(1, 1, (34, 30)), 3)
        self.assertEqual(p.action(1, 1, (30, 34)), 4)

    def test_passive_and_recheck(self):
        self.assertEqual(p.policy((10, 6), (10, 6)), (0, 3))
        h, b = p.outcome((10, 6), (10, 6), (0, 3))
        self.assertEqual(F(h, 4096), F(175, 256))
        self.assertEqual(F(b, 4096), F(15, 32))

    def test_predictive_with_one_success(self):
        no, yes = p.predictive(p.E, 1, 1)
        self.assertEqual(yes, 2**2 + 5**2 + 8**2 + 11**2 + 14**2)
        self.assertEqual(no + yes, 640)
        keep, mixed, cur, flip = p.errors(1, 1, 0, 0)[2:]
        self.assertEqual(keep, flip[::-1])
        self.assertEqual(mixed[0], mixed[1])
        self.assertEqual(cur[0], cur[1])

    def test_likelihood_weighted_mixture(self):
        keep, mixed, cur, flip = p.errors(1, 1, 1, 1)[2:]
        self.assertGreater(sum(keep), sum(flip))
        self.assertEqual(F(mixed[1], sum(mixed)), F(cur[1], sum(cur)))
        self.assertNotEqual(
            F(mixed[1], sum(mixed)), (F(keep[1], sum(keep)) + F(flip[1], sum(flip))) / 2
        )

    def test_small_off_grid_counts(self):
        rows = p.evaluate(1, 1)
        self.assertEqual(rows["informed"]["retained"], rows["retain"]["retained"])
        self.assertEqual(rows["current"]["mean"], rows["mixture"]["mean"])
        self.assertEqual(rows["current"]["reversed"]["samePlan"], 1)

    def test_two_old_observations_retain_magnitude(self):
        # Even when error direction is exchangeable, two old observations can
        # distinguish a nearly random channel from a reliable or reversed one.
        _, mixed, current, _ = p.errors(2, 2, 1, 1)[2:]
        self.assertGreater(F(mixed[1], sum(mixed)), F(current[1], sum(current)))
