import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_loach as m


class SmallChecks(unittest.TestCase):
    def test_sensor_order(self):
        self.assertEqual(m.outputs((1, 1, 0)), (-1, 1, 1, 1, -1, -1, 1, -1))

    def test_marginals_and_repeated_noise(self):
        p = m.prior(Q(1, 3), Q(2, 3))
        self.assertEqual(sum(p[4:]), Q(1, 3))
        a = m.observe(p, 0, 0, Q(1, 5))
        b = m.observe(a, 0, 1, Q(1, 5))
        self.assertEqual(tuple(x / sum(b) for x in b), p)

    def test_positive_tie(self):
        leaf = m.terminal((Q(1, 8),) * 8, 2)
        self.assertEqual(leaf.signs, (1, 1))
        self.assertEqual(leaf.tie_count, 2)
        self.assertEqual(leaf.hits, 1)

    def test_expensive_stop_and_uninformative_response(self):
        pool = m.families(m.plans(m.prior(Q(1, 3), Q(2, 3)), Q(1, 2), 2))
        self.assertEqual(len(pool["adaptive"]), 49)
        self.assertEqual(len(pool["adaptive_two"]), 27)
        self.assertEqual(len(pool["fixed_two"]), 9)
        self.assertEqual(m.winners(pool["adaptive"], Q())[0].first, m.STOP)
        best = {k: m.winners(v, Q(2)) for k, v in pool.items()}
        self.assertEqual(best["adaptive"][0].calls, 0)
        self.assertEqual(m.contrast(best, Q(2), "_two")["gain"], "0")

    def test_shared_perfect(self):
        p = m.prior(Q(1, 3), Q(1))
        pool = m.plans(p, Q(), 2)
        winner = m.winners(pool, Q(1, 9))[0]
        self.assertEqual(winner[:3], (0, -1, -1))
        self.assertEqual(winner.hits, 2)
        self.assertEqual(winner.calls, 1)
