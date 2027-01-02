import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_starling as s


class StarlingTest(unittest.TestCase):
    def test_recover_rational_roots(self):
        env = Q(1, 2), Q(3, 4), Q(3, 4)
        m = Q(1, 2), Q(5, 16), Q(7, 32)
        self.assertEqual(s.moments(env), m)
        self.assertEqual(s.recover(m), env)

    def test_unidentified_and_wrongly_ordered_atoms(self):
        for env in (
            (Q(1), Q(2, 3), Q(4, 5)),
            (Q(1, 2), Q(1, 2), Q(1, 2)),
            (Q(1, 2), Q(2, 3), Q(1, 4)),
        ):
            with self.assertRaises(ValueError):
                s.recover(s.moments(env))

    def test_each_fixed_design_once(self):
        self.assertEqual(
            list(s.partitions(4)),
            [(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)],
        )

    def test_identical_worlds_cannot_be_identified(self):
        env = Q(1, 2), Q(2, 3), Q(2, 3)
        row = s.evaluate((env, env), (2, 1))
        self.assertEqual(row["identify"], Q(1, 2))
        # 192/243 correct channel choices, plus perfect agreement cases.
        for name in ("mixture", "majority", "commit", "oracle"):
            self.assertEqual(row[name], Q(145, 162))

    def test_one_report_likelihoods(self):
        worlds = tuple((p, Q(2, 3), Q(2, 3)) for p in (Q(1, 3), Q(2, 3)))
        self.assertEqual(s.evaluate(worlds, (1,))["identify"], Q(5, 9))
        self.assertEqual(s.evaluate(worlds, ())["identify"], Q(1, 2))

    def test_independent_tools_and_ordered_words(self):
        env = Q(1, 2), Q(3, 4), Q(3, 4)
        den, dist = s.calibration((env, env), (1, 1))
        self.assertEqual(sum(dist.values()), 4)
        self.assertEqual({Q(key[0], den) for key in dist}, {Q(1, 4)})
        self.assertEqual(sum(s.word(env, 2, 1)), Q(3, 16))
        den, rows = s.counts((env, env), 2)
        self.assertEqual(Q(sum(rows[1][0]), den), Q(3, 8))
