import unittest
from fractions import Fraction

import rtm_repair_memodaydory_crossjack as c


class Crossjack(unittest.TestCase):
    def test_independent_tools(self):
        law = c.masses((1, 0, 0, 0))
        self.assertEqual(law[""], (7 * 1024, 1024))
        self.assertEqual(law["11"], (7 * 49, 49))
        self.assertEqual(law["01"], law["10"])
        for path in c.PATHS:
            self.assertEqual(Fraction(law[path][1], sum(law[path])), Fraction(1, 8))

    def test_tree_sizes(self):
        self.assertEqual([len(c.TREES[i]) for i in range(3)], [2, 6, 38])

    def test_third_moment(self):
        # Two mirrored distributions, each summing to four.
        a, b = (1, 0, 3, 0), (0, 3, 0, 1)
        self.assertEqual(c.moments(a), (4, 16, 76, 376))
        self.assertEqual(c.moments(b), (4, 16, 76, 424))
        for path in c.PATHS[:3]:
            self.assertEqual(c.from_moments(c.moments(a)[:3], path), c.masses(b)[path])
        self.assertEqual(c.masses(a)["01"], (3448, 3880))
        self.assertEqual(c.masses(b)["01"], (3880, 3448))
        self.assertEqual(c.from_moments(c.moments(a), "01"), (3448, 3880))
        pair = c.conflict([(a, c.masses(a)), (b, c.masses(b))], "01")
        self.assertEqual(pair["one"]["prior"], a)

    def test_stop_and_answer_tie(self):
        law = {"": (4, 4), "0": (3, 1), "1": (1, 3)}
        r = c.policy(law, 1, 4)[""]
        self.assertEqual((r.choices, r.answer, r.checks, r.hits), ((0, 1), 0, 0, 4))

    def test_one_observation(self):
        law = c.masses((1, 0, 0, 1))
        r = c.policy(law, 1, 16)[""]
        self.assertEqual(r.choices, (1,))
        self.assertEqual(Fraction(r.hits, 2 * c.UNIT), Fraction(91, 128))
        self.assertEqual(Fraction(r.net, 32 * c.UNIT), Fraction(83, 128))

    def test_regret_terms(self):
        law = c.masses((1, 0, 0, 0))
        full = c.policy(law, 1, 16)
        other = c.policy(c.masses((1, 0, 0, 1)), 1, 16)
        self.assertEqual(c.loss(law, full, other, 16), [c.UNIT, 0, 21 * c.UNIT // 8])


if __name__ == "__main__":
    unittest.main()
