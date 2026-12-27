"""Small exact checks of redraw shrinkage, without running the grid."""

import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_mistle as m


class Redraw(unittest.TestCase):
    def test_resampling_includes_same_type(self):
        self.assertEqual(m.shrink((1, 0, 0), 0), (12, 0, 0))
        self.assertEqual(m.shrink((1, 0, 0), 1), (10, 1, 1))
        self.assertEqual(m.shrink((1, 0, 0), 4), (4, 4, 4))

    def test_no_history(self):
        scores = m.evaluate(4, 3, 1, 0)
        self.assertEqual({Q(x, m.DEN) for row in scores for x in row}, {Q(55, 64)})

    def test_one_pair_by_event_enumeration(self):
        # q=2/8 and both error margins 3/8. At redraw 1/2, the current
        # type is the past type with probability 4/6 and each other 1/6.
        tables = ((16, 24, 24, 0), (25, 15, 15, 9), (40, 0, 0, 24))
        events = [[[[0, 0] for _ in range(2)] for _ in range(2)] for _ in range(4)]
        for old, now, verified, error, r in product(
            range(3), range(3), range(4), range(4), range(2)
        ):
            weight = (
                tables[old][verified]
                * (4 if old == now else 1)
                * tables[now][error]
                * (2 if r else 6)
            )
            e, s = divmod(error, 2)
            events[verified][e ^ r][s ^ r][r] += weight
        net = 0
        for history in events:
            for reply in history:
                prior = list(map(sum, zip(*reply, strict=True)))
                net += max(64 * max(prior), 64 * sum(map(max, reply)) - sum(prior))
        scores = m.evaluate(2, 3, 3, 1)
        self.assertEqual(Q(scores[2][2], m.DEN), Q(net, 3 * 64 * 6 * 64 * 8 * 64))
        for fixed in range(5):
            self.assertEqual(2 * scores[2][fixed], scores[0][fixed] + scores[4][fixed])

    def test_minimax_can_lose_locally(self):
        # A synthetic payoff table only. Its middle action hedges both extremes.
        table = tuple((4 - r, 4 - r, 2, r, r) for r in range(5))
        report = m.summarize([((1, 1, 1, 1), table)])
        summary = report["summary"]
        self.assertEqual(summary["minimaxRates"], [Q(1, 2)])
        self.assertEqual(summary["minimaxRegret"], Q(2, m.DEN))
        selected = summary["selected"][0]
        self.assertTrue(selected["allMinimax"])
        self.assertFalse(selected["allOptimal"])


if __name__ == "__main__":
    unittest.main()
