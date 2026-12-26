"""Hand checks only for GUNNEL."""

import unittest

import rtm_repair_memodaydory_gunnel as g


def case(weights):
    return (None, weights, *g.plan(weights))


class GunnelTest(unittest.TestCase):
    def test_all_zero_single_history(self):
        # Past state masses with independent errors are (18,6,2,6) / 128.
        self.assertEqual(g.history_denominator((0,)), 32768)
        self.assertEqual(
            next(g.histories((0,), 0)), ((0,), (0,), (0,), (2832, 464, 272, 1104))
        )
        # Copying makes past R=1 impossible, but the transition restores support.
        self.assertEqual(next(g.histories((1,), 2))[3], (3696, 176, 560, 240))

    def test_half_up_and_remainders(self):
        forecast = (4, 2, 1, 1)
        self.assertEqual(g.encode("marginals", 4, 4, 7, forecast), (2, 3))
        self.assertEqual(g.encode("marginals", 6, 4, 7, forecast), (4, 6))
        self.assertEqual(g.encode("forecast", 4, 4, 7, forecast), (2, 0, 0))
        self.assertEqual(g.encode("anchor", 4, 4, 7, (1, 1, 6, 0)), (2, 0, 0, 0))
        self.assertEqual(g.encode("anchor", 6, 4, 7, (1, 1, 6, 0)), (4, 0, 0, 1))

    def test_policy_order(self):
        self.assertEqual(g.policy_count((1,)), 10)
        self.assertEqual(g.policy_count((0, 1)), 52)
        self.assertEqual(g.policy_code(3, (3, 3), 4), 51)
        self.assertEqual(g.policy_code(2, (1, 2), 4), 26)
        # Equal perfect checks prefer C. A one-hit gain per 32 ties with stop.
        self.assertEqual(g.plan(((16, 16), (16, 0), (0, 16), (16, 0), (0, 16)))[1], 3)
        self.assertEqual(g.plan(((16, 16), (9, 8), (7, 8), (8, 8), (8, 8)))[1], 0)

    def test_selection_and_readout(self):
        informative = case(((16, 16), (16, 0), (0, 16), (8, 8), (8, 8)))
        zero = case(((32, 0), (16, 0), (16, 0), (16, 0), (16, 0)))
        one = case(((0, 32), (0, 16), (0, 16), (0, 16), (0, 16)))
        self.assertEqual(g.score_pool([informative]), (3, (992, 0, 0, 32)))
        self.assertEqual(g.score_pool([informative, zero]), (0, (1536, 480, 0, 0)))
        self.assertEqual(g.score_pool([zero, one]), (0, (1024, 0, 1024, 0)))
