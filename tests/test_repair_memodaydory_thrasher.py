"""Hand calculations for verified report pairs."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_thrasher as t


class ErrorPairs(unittest.TestCase):
    def test_marginals_and_bounds(self):
        self.assertEqual(t.laws(3, 1), ((32, 8, 24, 0), (35, 5, 21, 3), (40, 0, 16, 8)))
        self.assertEqual(t.laws(7, 7)[0], (0, 8, 8, 48))

    def test_multinomial_and_posterior(self):
        histories = dict(t.histories(3, 1, 2))
        # Both 11 versus one 00 and one 11 in either order.
        self.assertIn((0, 9, 64), histories)
        self.assertIn((0, 210, 640), histories)
        self.assertEqual(histories[0, 9, 64][3], 9 * 3 + 64 * 8)
        self.assertEqual(len(t.histories(3, 1, 0)), 1)

    def test_buy_stronger_signal(self):
        law = t.laws(3, 1)[1]
        policy = t.choose(4, law)
        self.assertEqual(policy, ((0, 1), (0, 1)))
        value, agree, reverse, read = t.score(4, law, policy)
        self.assertEqual((agree, reverse, read), (0, 0, t.DEN))
        self.assertEqual(Q(value, t.SCALE), Q(7, 8) - Q(1, 64))

    def test_reverse_and_skip(self):
        law = t.laws(7, 3)[1]
        rule = t.choose(4, law)
        self.assertEqual(rule, ((1,), (0,)))
        self.assertEqual(t.score(4, law, rule)[1:], (0, t.DEN, 0))
        self.assertEqual(t.choose(4, (16, 16, 16, 16)), ((0,), (0,)))
        self.assertEqual(t.choose(4, t.laws(1, 1)[2]), ((0,), (1,)))

    def test_zero_history(self):
        row = t.evaluate(4, 3, 1, 0)
        self.assertEqual(row["mean"]["prior"], row["mean"]["learned"])
        self.assertEqual(row["actions"]["recheck"], 1)
        self.assertEqual(row["mean"]["learned"], Q(55, 64))


if __name__ == "__main__":
    unittest.main()
